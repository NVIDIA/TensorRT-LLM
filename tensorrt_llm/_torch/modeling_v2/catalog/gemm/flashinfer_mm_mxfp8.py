# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer CUTLASS MXFP8 GEMM via `trtllm::flashinfer_mm_mxfp8`."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper, true_fp32_matmul
from .mxfp8_mxfp8_gemm_autotuned import dequantize_mxfp8, mxfp8_swizzled_scale_size

_BLOCK = 32


class FlashinferMmMxfp8(OpWrapper):
    """`act @ weight.T` for MXFP8 operands using FlashInfer's CUTLASS MXFP8 GEMM.

    Args:
        act: contiguous `[M, K]` float8_e4m3fn activation.
        act_scale: contiguous 1-D `uint8` 128x4-swizzled UE8M0 scales (`pad128(M) * pad4(K/32)`).
        weight: contiguous `[N, K]` float8_e4m3fn weight (passed transposed to `mm_mxfp8`).
        weight_scale: contiguous 1-D `uint8` 128x4-swizzled UE8M0 scales (`pad128(N) * pad4(K/32)`).
        output_dtype: `torch.bfloat16` or `torch.float16`.

    Returns:
        New contiguous `[M, N]` tensor of `output_dtype`.

    Fusion boundary: block-scaled MXFP8 GEMM only (no epilogue alpha/bias).
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="small decode batch M=4, bf16 output",
            spec=dict(m=4, n=1536, k=2048, output_dtype=torch.bfloat16),
        ),
        Cell(
            why="shared-expert / verify shape M=64, bf16 output",
            spec=dict(m=64, n=1536, k=4096, output_dtype=torch.bfloat16),
        ),
        Cell(
            why="prefill chunk M=1024 crossing 128-row scale tiles, fp16 output",
            spec=dict(m=1024, n=1024, k=2048, output_dtype=torch.float16),
        ),
    )

    note = """
    Registered only when `flashinfer.mm_mxfp8` is importable in the environment.
    Passes `use_8x4_sf_layout=False, backend="cutlass"` so both scale tensors match
    `trtllm::mxfp8_quantize(..., swizzled_layout=True)` and `block_scale_interleave`.

    Silent hazards guarded in `is_valid`:
    - `act` / `weight` not contiguous or K not divisible by 32
    - `act_scale` / `weight_scale` size mismatch against 128x4 swizzled layout
    - pointers off 16-byte alignment
    """

    def __call__(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.ops.trtllm.flashinfer_mm_mxfp8(
            act, act_scale, weight, weight_scale, output_dtype
        )

    def reference(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize both MXFP8 operands in fp32, true-fp32 matmul, cast to `output_dtype`."""
        with true_fp32_matmul():
            out = dequantize_mxfp8(act, act_scale) @ dequantize_mxfp8(weight, weight_scale).t()
        return out.to(output_dtype)

    def is_valid(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> None:
        assert act.dim() == 2 and weight.dim() == 2, "act and weight must be 2-D"
        m, k = act.shape
        n, wk = weight.shape
        assert wk == k and k % _BLOCK == 0, f"K ({k}) must match weight K ({wk}) and divide by 32"
        assert act.is_contiguous() and weight.is_contiguous(), "act and weight must be contiguous"
        assert act_scale.dim() == 1 and act_scale.numel() == mxfp8_swizzled_scale_size(m, k), (
            f"act_scale must be 1-D swizzled UE8M0 of size {mxfp8_swizzled_scale_size(m, k)}"
        )
        assert weight_scale.dim() == 1 and weight_scale.numel() == mxfp8_swizzled_scale_size(
            n, k
        ), f"weight_scale must be 1-D swizzled UE8M0 of size {mxfp8_swizzled_scale_size(n, k)}"
        for name, tensor in (
            ("act", act),
            ("act_scale", act_scale),
            ("weight", weight),
            ("weight_scale", weight_scale),
        ):
            assert tensor.data_ptr() % 16 == 0, f"{name} must be 16-byte aligned"


flashinfer_mm_mxfp8 = FlashinferMmMxfp8()
