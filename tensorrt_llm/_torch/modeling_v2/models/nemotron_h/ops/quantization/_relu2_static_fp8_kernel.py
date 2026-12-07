# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra shared-expert BF16 Relu2 and static E4M3 quantization in one launch."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

_WIDTH = 10240
_MAX_ROWS = 16384


@triton.jit
def _relu2_static_fp8_kernel(input_ptr, scale_ptr, output_ptr, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(input_ptr + offsets, mask=offsets < size, other=0.0).to(tl.float32)
    positive = tl.maximum(values, 0.0)
    # torch.square stores BF16 before the separate native quantizer reloads it.
    activation = (positive * positive).to(tl.bfloat16).to(tl.float32)
    scaled = activation * libdevice.rcp_rn(tl.load(scale_ptr).to(tl.float32))
    saturated = tl.minimum(tl.maximum(scaled, -448.0), 448.0)
    tl.store(output_ptr + offsets, saturated.to(output_ptr.dtype.element_ty), mask=offsets < size)


def launch_relu2_static_fp8(input: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Quantize contiguous CUDA BF16 ``input [M, 10240]``, at one FP32 scale."""
    if input.dtype != torch.bfloat16 or not input.is_cuda or not input.is_contiguous():
        raise ValueError("input must be a contiguous CUDA BF16 tensor")
    if input.ndim != 2 or input.shape[1] != _WIDTH or not 1 <= input.shape[0] <= _MAX_ROWS:
        raise ValueError(f"input must have shape [M, {_WIDTH}] with 1 <= M <= {_MAX_ROWS}")
    if (
        scales.dtype != torch.float32
        or scales.device != input.device
        or scales.numel() != 1
        or not scales.is_contiguous()
    ):
        raise ValueError("scales must hold one contiguous CUDA FP32 value on input's device")
    output = torch.empty(input.shape, device=input.device, dtype=torch.float8_e4m3fn)
    _relu2_static_fp8_kernel[(triton.cdiv(input.numel(), 1024),)](
        input, scales, output, input.numel(), BLOCK=1024, num_warps=4
    )
    return output
