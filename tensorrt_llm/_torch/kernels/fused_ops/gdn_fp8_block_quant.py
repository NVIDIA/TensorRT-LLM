# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN gated RMSNorm fused with packed 1x128 block-FP8 input quantization."""

import torch
import triton
import triton.language as tl

from ...modules.mamba.layernorm_gated import _row_sum_sq


@triton.jit(do_not_specialize=["M", "LD"])
def _gdn_norm_quant_kernel(
    X, Z, W, Q, SF, M, LD, ZS: tl.constexpr, EPS: tl.constexpr, R: tl.constexpr
) -> None:
    row = tl.program_id(0) * R + tl.arange(0, R)
    group = tl.program_id(1)
    heads = group * 4 + tl.arange(0, 4)
    col = tl.arange(0, 128)
    off = heads[:, None] * 128 + col[None, :]
    x = tl.load(
        X + row[:, None, None] * 6144 + off[None, :, :], mask=row[:, None, None] < M, other=0
    ).to(tl.float32)
    z = tl.load(
        Z + row[:, None, None].to(tl.int64) * ZS + off[None, :, :],
        mask=row[:, None, None] < M,
        other=0,
    ).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    # Preserve the native four-head reduction order for both token tile sizes.
    squares = _row_sum_sq(tl.reshape(x, (R * 4, 128)), R * 4, 32 // R, R, 4)
    var = tl.reshape(squares, (R, 4)) * (1.0 / 128.0)
    rstd = 1.0 / tl.sqrt(var + EPS)
    y = x * rstd[:, :, None] * w[None, None, :]
    gate = tl.sigmoid(z)
    gate *= z
    y *= gate
    # The separate gated norm stores BF16 before the block quantizer reads it.
    y = y.to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), 2), 1e-10)
    raw = amax * (1.0 / 448.0)
    exponent = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23).to(tl.uint32)
    inverse_scale = tl.exp2(127.0 - exponent.to(tl.float32))
    tl.store(
        Q + row[:, None, None] * 6144 + off[None, :, :],
        y * inverse_scale[:, :, None],
        mask=row[:, None, None] < M,
    )
    packed = tl.sum(exponent << (tl.arange(0, 4)[None, :] * 8), 1)
    tl.store(SF + group * LD + row, tl.where(row < M, packed, 0))


def _allocate_output(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = z.shape[0]
    ld = triton.cdiv(m, 4) * 4
    quant = torch.empty((m, 6144), device=z.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty_strided((ld, 12), (1, ld), device=z.device, dtype=torch.int32)
    return quant, scales[:m]


@torch.library.custom_op("trtllm::gdn_norm_fp8_block_quant", mutates_args=())
def gdn_norm_fp8_block_quant(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize BF16 ``x[M*48,128]``, gate by ``z[M,48,128]``, then quantize.

    ``weight[128]`` is BF16. The gate's token stride may exceed 6144; its
    head block is contiguous. Returns FP8 ``[M,6144]`` and column-major packed
    UE8M0 ``[M,12]`` scales with the leading dimension rounded up to four.
    """
    m = z.shape[0]
    assert x.is_cuda and x.device == z.device == weight.device
    assert x.dtype == z.dtype == weight.dtype == torch.bfloat16
    assert x.is_contiguous() and x.shape == (m * 48, 128)
    assert z.shape == (m, 48, 128) and z.stride()[1:] == (128, 1)
    assert weight.shape == (128,) and weight.is_contiguous()
    quant, scales = _allocate_output(z)
    if m:
        rows = 4 if m >= 1024 else 1
        ld = triton.cdiv(m, 4) * 4
        _gdn_norm_quant_kernel[(triton.cdiv(ld, rows), 12)](
            x,
            z,
            weight,
            quant,
            scales,
            m,
            ld,
            z.stride(0),
            eps,
            rows,
            num_warps=4,
        )
    return quant, scales


@gdn_norm_fp8_block_quant.register_fake
def _fake(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_output(z)
