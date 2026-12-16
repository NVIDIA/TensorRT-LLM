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

from ...attention.kernels.fused_qk_norm_rope_gate import _sigmoid_mul_pdl
from ...modules.fla.op import gdc_wait_with_memory_clobber
from ...modules.mamba.layernorm_gated import _row_sum_sq


def _allocate_output(x: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack four UE8M0 scales per word. Pad the column stride for 16-byte TMA alignment."""
    rows = x.shape[0]
    ld = (rows + 3) // 4 * 4
    quant = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty_strided((ld, width // 512), (1, ld), dtype=torch.int32, device=x.device)
    return quant, scales[:rows]


@triton.jit
def _block_scale(amax):
    # Round the E4M3 scale up to a power of two and store its biased exponent.
    raw = tl.maximum(amax, 1e-10) * (1.0 / 448.0)
    exponent = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23).to(tl.uint32)
    return exponent, tl.exp2(127.0 - exponent.to(tl.float32))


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
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    group = tl.program_id(1)
    blocks = group * 4 + tl.arange(0, 4)
    cols = blocks[:, None] * 128 + tl.arange(0, 128)[None, :]
    if PDL:
        gdc_wait_with_memory_clobber()
    x = tl.load(
        X + row[:, None, None].to(tl.int64) * XS + cols[None, :, :], row[:, None, None] < M, 0
    ).to(tl.float32)
    gate_cols = (cols // HD) * GH + cols % HD
    gate = tl.load(
        G + row[:, None, None].to(tl.int64) * GS + gate_cols[None, :, :], row[:, None, None] < M, 0
    ).to(tl.float32)
    y = (x * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    exponent, inverse_scale = _block_scale(tl.max(tl.abs(y), 2))
    tl.store(
        Q + row[:, None, None].to(tl.int64) * K + cols[None, :, :],
        y * inverse_scale[:, :, None],
        row[:, None, None] < M,
    )
    packed = tl.sum(exponent << (tl.arange(0, 4)[None, :] * 8), 1)
    tl.store(SF + group * LD + row, tl.where(row < M, packed, 0))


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
    quant, scales = _allocate_output(input, input.shape[1])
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
            num_warps=4,
            **({"launch_pdl": True} if pdl else {}),
        )
    return quant, scales


@sigmoid_mul_fp8_block_quant.register_fake
def _fake_gate(input: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_output(input, input.shape[1])


@triton.jit(do_not_specialize=["M", "LD"])
def _gdn_norm_quant_kernel(
    X, Z, W, Q, SF, M, LD, ZS: tl.constexpr, EPS: tl.constexpr, R: tl.constexpr
) -> None:
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    group = tl.program_id(1)
    heads = group * 4 + tl.arange(0, 4)
    col = tl.arange(0, 128)
    off = heads[:, None] * 128 + col[None, :]
    x = tl.load(
        X + row[:, None, None] * 6144 + off[None, :, :], mask=row[:, None, None] < M, other=0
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
    exponent, inverse_scale = _block_scale(tl.max(tl.abs(y), 2))
    tl.store(
        Q + row[:, None, None] * 6144 + off[None, :, :],
        y * inverse_scale[:, :, None],
        mask=row[:, None, None] < M,
    )
    packed = tl.sum(exponent << (tl.arange(0, 4)[None, :] * 8), 1)
    tl.store(SF + group * LD + row, tl.where(row < M, packed, 0))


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
    quant, scales = _allocate_output(z, 6144)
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
def _fake_gdn(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_output(z, 6144)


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
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    v = tl.load(X + row * K + col, (row < M) & (col < K), 0).to(tl.float32)
    r = tl.load(R + row * K + col, (row < M) & (col < K), 0).to(tl.float32)
    v = v + r
    tl.store(R + row * K + col, v, (row < M) & (col < K))
    inv = tl.rsqrt(tl.sum(v * v, 0) / K + EPS)
    w = tl.load(W + col, col < K, 0).to(tl.float32) + 1.0
    n = (v * inv * w).to(tl.bfloat16).to(tl.float32)
    n = tl.where(col < K, n, 0.0)
    tl.store(X + row * K + col, n, (row < M) & (col < K))
    blocks = tl.reshape(n, (B // 128, 128))
    exponent, inverse_scale = _block_scale(tl.max(tl.abs(blocks), 1))
    quant = tl.reshape(blocks * inverse_scale[:, None], (B,))
    tl.store(Y + row * K + col, quant, (row < M) & (col < K))
    exp4 = tl.reshape(exponent, (B // 512, 4))
    packed = tl.sum(exp4 << (tl.arange(0, 4)[None, :] * 8), 1)
    group = tl.arange(0, B // 512)
    tl.store(
        SF + group * LD + row, tl.where(row < M, packed, 0), (row < LD) & (group < tl.cdiv(K, 512))
    )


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

    Normalization uses the FP32 residual sum and FP32 ``weight[5120] + 1``.
    Round the output to BF16 before block quantization.
    """
    assert x.is_cuda and x.device == residual.device == weight.device
    assert x.dtype == residual.dtype == weight.dtype == torch.bfloat16
    assert x.ndim == 2 and x.shape[1] == 5120 and residual.shape == x.shape
    assert x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()
    assert weight.shape == (5120,) and not torch._C._overlaps(x, residual)
    quant, scales = _allocate_output(x, x.shape[1])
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
            triton.next_power_of_2(k),
            num_warps=4,
        )
    return quant, scales


@gemma_residual_norm_fp8_block_quant.register_fake
def _fake_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_output(x, x.shape[1])
