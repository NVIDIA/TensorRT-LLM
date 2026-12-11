# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Residual Gemma RMSNorm fused with packed 1x128 FP8 quantization."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M", "LD"])
def _gemma_norm_quant_kernel(
    X,
    R,
    W,
    Y,
    SF,
    M,
    LD,
    K: tl.constexpr,
    EPS: tl.constexpr,
    ROUND_RESID: tl.constexpr,
    WEIGHT_BF16: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    v = tl.load(X + row * K + col, (row < M) & (col < K), 0).to(tl.float32)
    r = tl.load(R + row * K + col, (row < M) & (col < K), 0).to(tl.float32)
    v = v + r
    tl.store(R + row * K + col, v, (row < M) & (col < K))
    if ROUND_RESID:
        v = v.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(v * v, 0) / K + EPS)
    w = tl.load(W + col, col < K, 0).to(tl.float32) + 1.0
    if WEIGHT_BF16:
        w = w.to(tl.bfloat16).to(tl.float32)
    n = (v * inv * w).to(tl.bfloat16).to(tl.float32)
    n = tl.where(col < K, n, 0.0)
    tl.store(X + row * K + col, n, (row < M) & (col < K))
    blocks = tl.reshape(n, (B // 128, 128))
    amax = tl.maximum(tl.max(tl.abs(blocks), 1), 1e-10)
    raw = amax * (1.0 / 448.0)
    exponent = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23).to(tl.uint32)
    invscale = tl.exp2(127.0 - exponent.to(tl.float32))
    quant = tl.reshape(blocks * invscale[:, None], (B,))
    tl.store(Y + row * K + col, quant, (row < M) & (col < K))
    exp4 = tl.reshape(exponent, (B // 512, 4))
    packed = tl.sum(exp4 << (tl.arange(0, 4)[None, :] * 8), 1)
    group = tl.arange(0, B // 512)
    tl.store(
        SF + group * LD + row, tl.where(row < M, packed, 0), (row < LD) & (group < tl.cdiv(K, 512))
    )


def _allocate_output(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    ld = triton.cdiv(m, 4) * 4
    quant = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty_strided((ld, k // 512), (1, ld), dtype=torch.int32, device=x.device)
    return quant, scales[:m]


@torch.library.custom_op(
    "trtllm::gemma_residual_norm_fp8_block_quant", mutates_args=("x", "residual")
)
def gemma_residual_norm_fp8_block_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update BF16 residual and normalized ``x[M,5120]`` and return packed FP8.

    Normalization uses the FP32 residual sum and FP32 ``weight[5120] + 1``;
    the norm output is rounded to BF16 before block quantization.
    """
    assert x.is_cuda and x.device == residual.device == weight.device
    assert x.dtype == residual.dtype == weight.dtype == torch.bfloat16
    assert x.ndim == 2 and x.shape[1] == 5120 and residual.shape == x.shape
    assert x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()
    assert weight.shape == (5120,) and not torch._C._overlaps(x, residual)
    quant, scales = _allocate_output(x)
    m, k = x.shape
    if m:
        ld = triton.cdiv(m, 4) * 4
        _gemma_norm_quant_kernel[(ld,)](
            x,
            residual,
            weight,
            quant,
            scales,
            m,
            ld,
            k,
            eps,
            False,
            False,
            triton.next_power_of_2(k),
            num_warps=4,
        )
    return quant, scales


@gemma_residual_norm_fp8_block_quant.register_fake
def _fake(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_output(x)
