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
"""Triton per-tensor static FP8 (E4M3) quantization wrapped as a torch.compile custom op.

Replaces ``native_static_fp8_per_tensor_quantize`` (``scaleMatrixPerTensorVec``) under
``torch.compile`` for large contiguous BF16 activations (e.g. ``[37757, 7168]`` and
``[37757, 5376]``). Bit-identical semantics to ``Fp8StaticQuantize.reference``:
``(x.float() * rcp_rn(scale)).clamp(-448.0, 448.0).to(float8_e4m3fn)``.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

# 8192 elems / 256 threads = 32 elems/thread -> 4x LDG.128 + 2x STG.128,
# ~50% occupancy (4 CTAs/SM) on SM100 with 64 KB/SM streaming reads in flight.
_BLOCK_SIZE = 8192
_NUM_WARPS = 8


@triton.jit
def _h3_fp8_static_quant_kernel(
    x_ptr,
    scale_ptr,
    y_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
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
    "trtllm::minimax_h3_fp8_static_quant",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _minimax_h3_fp8_static_quant_op(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError(
            f"minimax_h3_fp8_static_quant expects CUDA bfloat16 input, got {x.dtype} on {x.device}"
        )
    if scale.dtype != torch.float32 or scale.numel() != 1 or scale.device != x.device:
        raise ValueError(
            "minimax_h3_fp8_static_quant expects 1-element float32 scale on the input device"
        )
    output = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    numel = x.numel()
    if numel > 0:
        grid = (triton.cdiv(numel, _BLOCK_SIZE),)
        _h3_fp8_static_quant_kernel[grid](
            x,
            scale,
            output,
            numel,
            BLOCK_SIZE=_BLOCK_SIZE,
            num_warps=_NUM_WARPS,
        )
    return output


@_minimax_h3_fp8_static_quant_op.register_fake
def _(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape, dtype=torch.float8_e4m3fn)


def h3_fp8_static_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Quantize contiguous CUDA BF16 ``x`` to float8_e4m3fn with static FP32 ``scale``."""
    return torch.ops.trtllm.minimax_h3_fp8_static_quant(x, scale)
