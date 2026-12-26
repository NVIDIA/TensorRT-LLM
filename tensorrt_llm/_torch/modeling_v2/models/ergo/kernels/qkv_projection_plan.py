# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile the local and global TP16 verification projections at model load."""

from __future__ import annotations

import torch

HIDDEN = 8192
Q_HEADS = 4
HEAD_DIM = 128
OUTPUT = (Q_HEADS + 2) * HEAD_DIM
ROWS = 9
PAGE = 32


class QkvProjectionPlan:
    """Bind two SM103 launches to the target device before CUDA graph capture.

    Args:
        device: The model device.
        eps: RMS normalization epsilon.
        theta: Rotary embedding base.
        enable_pdl: Enable programmatic dependent launch.
    """

    def __init__(self, device: torch.device, *, eps: float, theta: float, enable_pdl: bool) -> None:
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute
        from cutlass import Int32, Int64

        from .qkv_projection import ErgoQkvProjectionKernel

        self.eps = eps
        self.theta = theta
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability() != (
                10,
                3,
            ):
                raise ValueError("Prepare the TP16 QKV projection on SM103 before capture")
            self.device = torch.device("cuda", torch.cuda.current_device())
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            z = Int64(0)
            args = (z, z, z, z, z, z, z, Int32(0), z, stream)
            self._local = cute.compile(ErgoQkvProjectionKernel(True, eps, theta, enable_pdl), *args)
            self._global = cute.compile(
                ErgoQkvProjectionKernel(False, eps, theta, enable_pdl), *args
            )

    def supports(self, x: torch.Tensor, weight: torch.Tensor) -> bool:
        """Check the BF16 operands and the alignment of their TMA views."""
        return (
            x.device == weight.device == self.device
            and x.dtype == weight.dtype == torch.bfloat16
            and x.shape == (ROWS, HIDDEN)
            and weight.shape == (HIDDEN, OUTPUT)
            and x.is_contiguous()
            and weight.stride() == (1, HIDDEN)
            and x.data_ptr() % 128 == 0
            and weight.data_ptr() % 128 == 0
        )

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        qk_weight: torch.Tensor,
        positions: torch.Tensor | None,
        pool: torch.Tensor | None,
        table: torch.Tensor | None,
        lengths: torch.Tensor | None,
        width: int,
    ) -> torch.Tensor:
        """Launch local RoPE or global E4M3 append for one verify block."""
        import cuda.bindings.driver as cuda
        from cutlass import Int32, Int64

        if not self.supports(x, weight) or width != ROWS:
            raise ValueError("The TP16 QKV projection requires one nine-row verification block")
        if (
            qk_weight.shape != (2, HEAD_DIM)
            or qk_weight.dtype != torch.float32
            or qk_weight.device != self.device
            or not qk_weight.is_contiguous()
        ):
            raise ValueError("Expected contiguous FP32 QK weights of shape [2, 128]")
        if positions is not None:
            if (
                pool is not None
                or table is not None
                or lengths is not None
                or positions.device != self.device
                or positions.dtype != torch.int32
                or positions.shape != (ROWS,)
                or not positions.is_contiguous()
            ):
                raise ValueError("Local QKV requires nine contiguous int32 positions")
            fn = self._local
            pos = positions.data_ptr()
            pages = offsets = stride = seq = 0
        else:
            if (
                pool is None
                or table is None
                or lengths is None
                or not pool.device == table.device == lengths.device == self.device
                or pool.dtype != torch.float8_e4m3fn
                or not pool.is_contiguous()
                or pool.shape[1:] != (1, PAGE, HEAD_DIM)
                or table.dtype != torch.int32
                or table.ndim != 3
                or table.shape[:2] != (1, 2)
                or table.stride(2) != 1
                or lengths.dtype != torch.int32
                or lengths.shape != (1,)
            ):
                raise ValueError(
                    "Global QKV requires a TP16 E4M3 pool, page table and sequence length"
                )
            fn = self._global
            pos = 0
            pages, offsets, stride, seq = (
                pool.data_ptr(),
                table.data_ptr(),
                table.stride(1),
                lengths.data_ptr(),
            )
        out = torch.empty((ROWS, OUTPUT), device=self.device, dtype=x.dtype)
        fn(
            Int64(x.data_ptr()),
            Int64(weight.data_ptr()),
            Int64(out.data_ptr()),
            Int64(qk_weight.data_ptr()),
            Int64(pos),
            Int64(pages),
            Int64(offsets),
            Int32(stride),
            Int64(seq),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        return out
