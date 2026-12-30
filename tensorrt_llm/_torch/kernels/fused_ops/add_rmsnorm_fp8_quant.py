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
"""Fused residual add + RMSNorm + FP8 (E4M3) quantization.

Both modes update the residual as in flashinfer's fused add + RMSNorm and round the
normalized activation to bf16. The reduction order can differ from flashinfer by one ulp.
Static quantization writes both this activation and its FP8 copy. Packed block
quantization leaves the input intact and writes FP8 with UE8M0 scales.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from ..fp8_block_layout import quantize_packed_fp8


@triton.jit(do_not_specialize=["packed_rows"])
def _add_rmsnorm_fp8_quant_kernel(
    input_ptr,
    residual_ptr,
    weight_ptr,
    scale_ptr,
    fp8_ptr,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    packed_rows=None,
):
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    row = tl.program_id(0).to(tl.int64)
    if packed_rows is not None:
        mask = mask & (row < packed_rows)
    offsets = row * N + cols

    x = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x += tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(residual_ptr + offsets, x.to(residual_ptr.dtype.element_ty), mask=mask)

    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rstd * (weight + WEIGHT_OFFSET)).to(input_ptr.dtype.element_ty)
    if packed_rows is not None:
        # The grid includes the padded scale rows. Only the residual is updated in-place.
        blocks = tl.reshape(normed.to(tl.float32), (BLOCK_N // 512, 4, 128))
        quant, packed = quantize_packed_fp8(blocks)
        tl.store(fp8_ptr + offsets, tl.reshape(quant, (BLOCK_N,)), mask=mask)
        group = tl.arange(0, BLOCK_N // 512)
        tl.store(
            scale_ptr + group * tl.num_programs(0) + row,
            tl.where(row < packed_rows, packed, 0),
            group < N // 512,
        )
        return
    tl.store(input_ptr + offsets, normed, mask=mask)

    # A correctly rounded reciprocal and then a multiply, as in scaleMatrixPerTensorVec
    # (cudaFp8Utils.cu), so the E4M3 bits match the C++ static quantization.
    inv_scale = tldevice.rcp_rn(tl.load(scale_ptr).to(tl.float32))
    fp8 = (normed.to(tl.float32) * inv_scale).to(fp8_ptr.dtype.element_ty)
    tl.store(fp8_ptr + offsets, fp8, mask=mask)


def add_rmsnorm_fp8_quant_supported(input: torch.Tensor, residual: torch.Tensor) -> bool:
    """Whether ``add_rmsnorm_fp8_quant`` handles this input/residual pair."""
    return (
        input.dtype == residual.dtype == torch.bfloat16
        and input.shape == residual.shape
        and input.is_contiguous()
        and residual.is_contiguous()
        and 0 < input.shape[-1] <= 16384
    )


def add_rmsnorm_fp8_quant(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    use_gemma: bool = False,
) -> torch.Tensor:
    """Fused ``residual += input``, ``input = rmsnorm(residual)`` and FP8 quantize.

    Args:
        input: Contiguous bf16 tensor [..., H]; overwritten with the normalized
            activation.
        residual: Contiguous bf16 tensor shaped like ``input``; overwritten
            with ``input + residual``.
        weight: [H] RMSNorm weight; Gemma-style norms scale by ``1 + weight``.
        scale: One-element fp32 static input scale of the consuming FP8 Linear.
        eps: RMSNorm epsilon.
        use_gemma: Whether the norm scales by ``1 + weight``.

    Returns:
        The float8_e4m3fn quantization of the normalized activation,
        ``fp8(input / scale)``, shaped like ``input``.
    """
    assert add_rmsnorm_fp8_quant_supported(input, residual)
    assert scale.dtype == torch.float32 and scale.numel() == 1
    hidden_size = input.shape[-1]
    assert weight.shape == (hidden_size,)

    fp8 = torch.empty_like(input, dtype=torch.float8_e4m3fn)
    num_rows = input.numel() // hidden_size
    if num_rows == 0:
        return fp8
    block_n = triton.next_power_of_2(hidden_size)
    _add_rmsnorm_fp8_quant_kernel[(num_rows,)](
        input,
        residual,
        weight,
        scale,
        fp8,
        eps,
        hidden_size,
        block_n,
        1.0 if use_gemma else 0.0,
        num_warps=min(max(block_n // 256, 4), 16),
    )
    return fp8
