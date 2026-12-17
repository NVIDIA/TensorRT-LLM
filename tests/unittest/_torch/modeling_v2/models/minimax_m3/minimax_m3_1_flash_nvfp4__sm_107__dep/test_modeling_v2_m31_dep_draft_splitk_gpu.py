# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFT_SPLITK and DRAFT_ROWS_MXFP8 on SM107: the 2-way split-K CuTe DSL GEMM of the drafter's o_proj /
down_proj shapes against cuBLASLt algo 66 on the same MXFP8 operands (same products, fp32 per K half, the halves met
in bf16: about one bf16 rounding) and deterministic; ``quantize_rows_mxfp8`` bit for bit
``trtllm::mxfp8_quantize(x, True)``, zero-filling the split-K output it is given (DRAFT_SPLITK_ZFOLD)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import m31_mxfp8_cublaslt, m31_rubin_mxfp8
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    drafter_mxfp8,
    gemm_provider,
)


def _sm107():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(
    not _sm107() or m31_mxfp8_cublaslt.op() is None, reason="SM107 with the MXFP8 cuBLASLt op"
)

O_PROJ = (6144, 8192)


def _operands(n, k, rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    x = torch.randn(rows, k, device="cuda", generator=gen).to(torch.bfloat16)
    w8, w_sf = torch.ops.trtllm.mxfp8_quantize(w, True)
    a8, a_sf = torch.ops.trtllm.mxfp8_quantize(x, True)
    return a8, a_sf, w8, w_sf


def _rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("rows", [35, 56, 70, 126])
@pytest.mark.parametrize("shape", sorted(drafter_mxfp8.SPLITK_SHAPES))
def test_split_k_matches_algo_66(shape, rows):
    tactic = gemm_provider.RUBIN_SPLIT_K2
    a8, a_sf, w8, w_sf = _operands(*shape, rows, seed=rows)
    ref = m31_mxfp8_cublaslt.run(a8, a_sf, w8, w_sf, gemm_provider.CUBLASLT_ALGO66, "test")
    out = m31_rubin_mxfp8.run(a8, a_sf, w8, w_sf, tactic, "test")
    assert ref is not None and out is not None
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert _rel(out, ref) < 1e-2
    assert torch.equal(out, m31_rubin_mxfp8.run(a8, a_sf, w8, w_sf, tactic, "test"))


def _kernels():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.swiglu_mxfp8 import (  # noqa: E501
        quantize_rows_mxfp8,
        swiglu_mxfp8,
    )

    return swiglu_mxfp8, quantize_rows_mxfp8


def _nan_filled(rows, cols):
    return torch.full((rows, cols), -1, dtype=torch.int16, device="cuda").view(torch.bfloat16)


def _all_zero(t):
    return bool((t.view(torch.int16) == 0).all())


@pytest.mark.parametrize("rows", [1, 7, 56, 70, 126, 200])
@pytest.mark.parametrize("with_zero", [False, True])
def test_rows_quantize_is_mxfp8_quantize(rows, with_zero):
    _, rows_quantize = _kernels()
    gen = torch.Generator(device="cuda").manual_seed(100 + rows)
    x = torch.randn(rows, O_PROJ[1], device="cuda", generator=gen).to(torch.bfloat16)
    x[0] = 0
    if rows > 2:
        x[1] *= 1e4
        x[2] *= 1e-6
    q_ref, sf_ref = torch.ops.trtllm.mxfp8_quantize(x, True)
    q = torch.empty(rows, O_PROJ[1], dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.full(
        (drafter_mxfp8.scale_bytes(rows, O_PROJ[1]),), 9, dtype=torch.uint8, device="cuda"
    )
    zero = _nan_filled(rows, O_PROJ[0]) if with_zero else None
    rows_quantize(x, q, sf, enable_pdl=True, **({"zero": zero} if with_zero else {}))
    torch.cuda.synchronize()
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(sf, sf_ref.reshape(-1))
    assert zero is None or _all_zero(zero)
