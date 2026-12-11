# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 sigmoid output gate fused with packed 1x128 block-FP8 quantization."""

import torch
import triton
import triton.language as tl

from ...attention.kernels.fused_qk_norm_rope_gate import _sigmoid_mul_pdl
from ...modules.fla.op import gdc_wait_with_memory_clobber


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
    # The separate gate stores BF16 before the original block quantizer reads it.
    y = (x * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y), 2), 1e-10)
    raw = amax * (1.0 / 448.0)
    exponent = ((raw.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23).to(tl.uint32)
    inverse_scale = tl.exp2(127.0 - exponent.to(tl.float32))
    tl.store(
        Q + row[:, None, None].to(tl.int64) * K + cols[None, :, :],
        y * inverse_scale[:, :, None],
        row[:, None, None] < M,
    )
    packed = tl.sum(exponent << (tl.arange(0, 4)[None, :] * 8), 1)
    tl.store(SF + group * LD + row, tl.where(row < M, packed, 0))


def _allocate_output(input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = input.shape
    ld = (m + 3) // 4 * 4
    quant = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=input.device)
    scales = torch.empty_strided((ld, k // 512), (1, ld), dtype=torch.int32, device=input.device)
    return quant, scales[:m]


@torch.library.custom_op("trtllm::sigmoid_mul_fp8_block_quant", mutates_args=())
def sigmoid_mul_fp8_block_quant(
    input: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate BF16 rows, then quantize with packed UE8M0 scales per 128 columns."""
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
    quant, scales = _allocate_output(input)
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
def _fake(input: torch.Tensor, gate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _allocate_output(input)
