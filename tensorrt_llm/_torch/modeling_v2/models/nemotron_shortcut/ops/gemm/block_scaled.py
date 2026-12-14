# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain-Torch block-scale decoding shared by numeric references in this family."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize


def mxfp8_dequantize(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode E4M3 rows and their 128x4-swizzled UE8M0 scale bytes."""
    rows, width = data.shape
    cols = width // 32
    r = torch.arange(rows, device=data.device)[:, None]
    c = torch.arange(cols, device=data.device)[None, :]
    index = c % 4 + (c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4
    index = index + (r // 128) * (128 * ((cols + 3) // 4 * 4))
    exponent = scales.view(torch.uint8).flatten()[index].float() - 127
    return (data.float().reshape(rows, cols, 32) * torch.exp2(exponent[..., None])).reshape(
        rows, width
    )


def mxfp8_roundtrip(x: torch.Tensor) -> torch.Tensor:
    data, scale = mxfp8_quantize.reference(x.contiguous(), swizzled_layout=False, alignment=128)
    rows, width = data.shape
    return (
        data.float().reshape(rows, width // 32, 32)
        * torch.exp2(scale.float().reshape(rows, -1, 1) - 127)
    ).reshape(rows, width)


def nvfp4_roundtrip(x: torch.Tensor, inverse_scale: torch.Tensor) -> torch.Tensor:
    packed, scales = fp4_quantize.reference(x.contiguous(), inverse_scale, 16)
    return nvfp4_gemm._dequantize(packed, scales)
