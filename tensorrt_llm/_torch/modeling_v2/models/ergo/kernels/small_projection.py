# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One SM103 launch plan for the TP16 attention and shared expert output projections."""

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int64

from .small_projection_kernel import INPUT_WIDTH, OUTPUT_WIDTH, ROWS, ErgoSmallProjectionKernel


class SmallProjectionPlan:
    """Compile the projection on the model device before CUDA graph capture.

    Args:
        device: CUDA device that owns both operands.
        enable_pdl: Enable programmatic dependent launch for this kernel.
    """

    def __init__(self, device: torch.device, enable_pdl: bool) -> None:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability() != (
                10,
                3,
            ):
                raise ValueError("Prepare the projection on SM103 before CUDA graph capture")
            self._device = torch.device("cuda", torch.cuda.current_device())
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            zero = Int64(0)
            self._launch = cute.compile(
                ErgoSmallProjectionKernel(enable_pdl), zero, zero, zero, stream
            )

    def supports(self, x: torch.Tensor, weight: torch.Tensor) -> bool:
        """Check BF16 shapes, layout and alignment for both tensor maps."""
        return (
            x.device == weight.device == self._device
            and x.dtype == weight.dtype == torch.bfloat16
            and x.shape == (ROWS, INPUT_WIDTH)
            and weight.shape == (INPUT_WIDTH, OUTPUT_WIDTH)
            and x.is_contiguous()
            and weight.stride() == (1, INPUT_WIDTH)
            and x.data_ptr() % 128 == 0
            and weight.data_ptr() % 128 == 0
        )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Multiply BF16 `x[9, 512]` by column-major BF16 `weight[512, 8192]`."""
        if not self.supports(x, weight):
            raise ValueError("Invalid operands for the TP16 output projection")
        out = torch.empty((ROWS, OUTPUT_WIDTH), device=x.device, dtype=x.dtype)
        self._launch(
            Int64(x.data_ptr()),
            Int64(weight.data_ptr()),
            Int64(out.data_ptr()),
            cuda.CUstream(torch.cuda.current_stream(self._device).cuda_stream),
        )
        return out
