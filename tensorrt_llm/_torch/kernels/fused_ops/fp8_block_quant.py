# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fuse BF16 prefill operations with the block-FP8 input conversion for DeepGEMM.

All paths round the intermediate to BF16 before they compute each 128-column scale.
This preserves the quantization boundary of the separate operations.
"""

import torch
import triton
import triton.language as tl

from ...attention.kernels.fused_qk_norm_rope_gate import _fused_sigmoid_mul_kernel, _sigmoid_mul_pdl
from ...modules.mamba.layernorm_gated import _row_sum_sq
from ..fp8_block_layout import allocate_packed_fp8, quantize_packed_fp8
from .add_rmsnorm_fp8_quant import _add_rmsnorm_fp8_quant_kernel, add_rmsnorm_fp8_quant_supported


@triton.jit(do_not_specialize=["M", "LD"])
def _gate_quant_kernel(
    X,
    G,
    Q,
    SF,
    M,
    LD,
    K: tl.constexpr,
    XS: tl.constexpr,
    GS: tl.constexpr,
    HD: tl.constexpr,
    GH: tl.constexpr,
    PDL: tl.constexpr,
) -> None:
    # Specialize projection strides for packed output without recompiling the
    # in-place or static-scale callers for each layout.
    _fused_sigmoid_mul_kernel(
        Q, X, G, SF, K, XS, GS, GH, K, HD, 512, LAUNCH_WITH_PDL=PDL, packed_layout=(M, LD)
    )


@torch.library.custom_op("trtllm::sigmoid_mul_fp8_block_quant", mutates_args=())
def sigmoid_mul_fp8_block_quant(
    input: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multiply BF16 input [M,K] by the sigmoid of a BF16 gate [M,K] or [M,H,D].

    For a strided gate, H * D must equal K. Return FP8 [M,K] and column-major
    int32 [M,K/512] scales. Each word packs four UE8M0 scales.
    """
    assert input.is_cuda and input.dtype == gate.dtype == torch.bfloat16
    assert input.ndim == 2 and input.stride(-1) == 1 and input.shape[1] % 512 == 0
    assert gate.device == input.device and gate.shape[0] == input.shape[0]
    assert gate.stride(-1) == 1
    if gate.ndim == 3:
        assert gate.shape[1] * gate.shape[2] == input.shape[1]
        head_dim, head_stride = gate.shape[2], gate.stride(1)
    else:
        assert gate.ndim == 2 and gate.shape == input.shape
        head_dim = head_stride = input.shape[1]
    quant, scales = allocate_packed_fp8(input, input.shape[1])
    m, k = input.shape
    if m:
        pdl = _sigmoid_mul_pdl(input.device.index)
        _gate_quant_kernel[(triton.cdiv(m, 4), k // 512)](
            input,
            gate,
            quant,
            scales,
            m,
            triton.cdiv(m, 4) * 4,
            k,
            input.stride(0),
            gate.stride(0),
            head_dim,
            head_stride,
            pdl,
            **({"launch_pdl": True} if pdl else {}),
        )
    return quant, scales


@sigmoid_mul_fp8_block_quant.register_fake
def _fake_gate(input: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return allocate_packed_fp8(input, input.shape[1])


@triton.jit(do_not_specialize=["M", "LD"])
def _gdn_norm_quant_kernel(
    X, Z, W, Q, SF, M, LD, ZS, K: tl.constexpr, EPS: tl.constexpr, R: tl.constexpr
) -> None:
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    group = tl.program_id(1)
    heads = group * 4 + tl.arange(0, 4)
    col = tl.arange(0, 128)
    off = heads[:, None] * 128 + col[None, :]
    x = tl.load(
        X + row[:, None, None] * K + off[None, :, :], mask=row[:, None, None] < M, other=0
    ).to(tl.float32)
    z = tl.load(
        Z + row[:, None, None] * ZS + off[None, :, :],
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
    y = y.to(tl.bfloat16).to(tl.float32)
    quant, packed = quantize_packed_fp8(y)
    tl.store(
        Q + row[:, None, None] * K + off[None, :, :],
        quant,
        mask=row[:, None, None] < M,
    )
    tl.store(SF + group * LD + row, tl.where(row < M, packed, 0))


@torch.library.custom_op("trtllm::gdn_norm_fp8_block_quant", mutates_args=())
def gdn_norm_fp8_block_quant(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize BF16 ``x[M*H,128]``, gate by ``z[M,H,128]``, then quantize.

    ``weight[128]`` is BF16. Each token has a contiguous gate block.
    The token stride can vary. Return FP8 ``[M,H*128]`` and column-major packed
    UE8M0 ``[M,H/4]`` scales with the leading dimension rounded up to four.
    """
    m, heads, head_dim = z.shape
    assert head_dim == 128 and heads > 0 and heads % 4 == 0
    width = heads * head_dim
    assert x.is_cuda and x.device == z.device == weight.device
    assert x.dtype == z.dtype == weight.dtype == torch.bfloat16
    assert x.is_contiguous() and x.shape == (m * heads, head_dim)
    assert z.stride()[1:] == (head_dim, 1)
    assert weight.shape == (128,) and weight.is_contiguous()
    quant, scales = allocate_packed_fp8(z, width)
    if m:
        rows = 4
        ld = triton.cdiv(m, 4) * 4
        _gdn_norm_quant_kernel[(triton.cdiv(ld, rows), heads // 4)](
            x,
            z,
            weight,
            quant,
            scales,
            m,
            ld,
            z.stride(0),
            width,
            eps,
            rows,
        )
    return quant, scales


@gdn_norm_fp8_block_quant.register_fake
def _fake_gdn(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return allocate_packed_fp8(z, z.shape[1] * z.shape[2])


@torch.library.custom_op("trtllm::gemma_residual_norm_fp8_block_quant", mutates_args=("residual",))
def gemma_residual_norm_fp8_block_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update the BF16 residual for ``x[M,K]`` and return packed FP8.

    Normalization uses the FP32 residual sum and FP32 ``weight[K] + 1``.
    Round the output to BF16 before block quantization. Leave the input unchanged.
    """
    assert x.is_cuda and x.device == residual.device == weight.device
    assert x.dtype == residual.dtype == weight.dtype == torch.bfloat16
    assert x.ndim == 2 and x.shape[1] % 512 == 0
    assert add_rmsnorm_fp8_quant_supported(x, residual) and not torch._C._overlaps(x, residual)
    assert weight.shape == (x.shape[1],) and weight.is_contiguous()
    quant, scales = allocate_packed_fp8(x, x.shape[1])
    m, k = x.shape
    if m:
        ld = triton.cdiv(m, 4) * 4
        # Gemma adds one to the weight. Keep the four-warp block reduction.
        _add_rmsnorm_fp8_quant_kernel[(ld,)](
            x, residual, weight, scales, quant, eps, k, triton.next_power_of_2(k), 1.0, m
        )
    return quant, scales


@gemma_residual_norm_fp8_block_quant.register_fake
def _fake_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return allocate_packed_fp8(x, x.shape[1])
