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
"""Per-tensor static FP8 (E4M3) quantization of a bf16 activation.

Bit-identical to ``static_quantize_e4m3_per_tensor``: both multiply by the correctly rounded
reciprocal of the scale and round to nearest even, saturating at +-448. Wrapped as an opaque
``torch.library.custom_op`` so ``torch.compile`` preserves the single vectorized kernel.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

_BLOCK_SIZE = 8192
_NUM_WARPS = 8


@triton.jit
def _fp8_static_quant_kernel(x_ptr, scale_ptr, y_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_SIZE
    x_blk = x_ptr + base
    y_blk = y_ptr + base
    offs = tl.arange(0, BLOCK_SIZE)
    inv_scale = tldevice.rcp_rn(tl.load(scale_ptr).to(tl.float32))
    if base + BLOCK_SIZE <= numel:
        x = tl.load(x_blk + offs, eviction_policy="evict_first").to(tl.float32)
        y = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0).to(y_ptr.dtype.element_ty)
        tl.store(y_blk + offs, y)
    else:
        rem = (numel - base).to(tl.int32)
        mask = offs < rem
        x = tl.load(x_blk + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        y = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0).to(y_ptr.dtype.element_ty)
        tl.store(y_blk + offs, y, mask=mask)


@torch.library.custom_op(
    "trtllm::visual_gen_fp8_static_quantize",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _fp8_static_quant_op(input: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if not input.is_contiguous():
        input = input.contiguous()
    if input.dtype != torch.bfloat16 or not input.is_cuda:
        raise ValueError(
            f"visual_gen_fp8_static_quantize expects CUDA bfloat16 input, got {input.dtype} on {input.device}"
        )
    if scale.dtype != torch.float32 or scale.numel() != 1 or scale.device != input.device:
        raise ValueError(
            "visual_gen_fp8_static_quantize expects 1-element float32 scale on the input device"
        )
    output = torch.empty(input.shape, dtype=torch.float8_e4m3fn, device=input.device)
    numel = input.numel()
    if numel > 0:
        _fp8_static_quant_kernel[(triton.cdiv(numel, _BLOCK_SIZE),)](
            input, scale, output, numel, BLOCK_SIZE=_BLOCK_SIZE, num_warps=_NUM_WARPS
        )
    return output


@_fp8_static_quant_op.register_fake
def _(input: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    del scale
    return input.new_empty(input.shape, dtype=torch.float8_e4m3fn)


def fp8_static_quant(input: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Quantize ``input`` to float8_e4m3fn with the static per-tensor ``scale``.

    Args:
        input: Contiguous bf16 tensor of any shape.
        scale: One-element fp32 tensor; the output is ``fp8(input / scale)``.

    Returns:
        A float8_e4m3fn tensor with the shape of ``input``.
    """
    return torch.ops.trtllm.visual_gen_fp8_static_quantize(input, scale)
