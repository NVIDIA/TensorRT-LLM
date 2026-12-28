# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SwiGLU (`silu(gate) * up`) + dynamic 1x128 FP8 quantization with packed UE8M0 scales.

Wraps ``torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0`` with
``use_r128c4_layout=False`` so its ``(codes, scale)`` pair feeds
``fp8_prequantized_swap_ab_gemm`` directly without a BF16 activation round-trip.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

#: Per-rank SwiGLU output widths (`N = gate_up.shape[1] // 2`) for Mistral Large 4 TP4/TP8/TP16.
_SITES = {
    6144: "dense layer-0 down at tp4 (24576 / 4)",
    3072: "dense layer-0 down at tp8 (24576 / 8)",
    1536: "shared-expert down at tp4 (6144 / 4)",
    768: "shared-expert down at tp8 (6144 / 8, partial last scale word)",
    384: "shared-expert down at tp16 (6144 / 16, partial scale word)",
}


class SiluAndMulFp8Quantize1x128PackedUe8m0(OpWrapper):
    """Fused ``silu(x[:, :N]) * x[:, N:]`` followed by 1x128 UE8M0 FP8 quantization.

    Takes contiguous BF16 ``[M, 2N]`` (``[gate | up]``, ``N % 16 == 0``) on SM100-family GPUs
    and returns ``(codes, scale)`` matching :data:`fp8_quantize_1x128_packed_ue8m0`:
    - ``codes``: contiguous ``float8_e4m3fn [M, N]``
    - ``scale``: ``int32 [M, ceil(ceil(N / 128) / 4)]`` with MN-major strides ``(1, align(M, 4))``
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"graph decode M={m}, N={n} ({_SITES[n]})",
                spec=dict(m=m, n=n, graph=True),
            )
            for n in _SITES
            for m in (1, 4, 8, 16)
        ),
        *(
            Cell(
                why=f"eager M={m}, N={n} ({_SITES[n]})",
                spec=dict(m=m, n=n, graph=False),
            )
            for n in _SITES
            for m in (3, 5, 1023, 4096)
        ),
    )

    note = """
    Fused C++ SM100-family kernel (`torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0`
    with `swiglu_limit=None, use_r128c4_layout=False`) replacing separate `flashinfer_silu_and_mul`
    and `fp8_quantize_1x128_packed_ue8m0` launches on Mistral Large 4 dense and shared MLPs.
    """

    def __call__(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(input, None, False)

    def reference(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact FP32 SwiGLU rounded to BF16, then exact 1x128 UE8M0 quantization."""
        gate, up = input.float().chunk(2, dim=-1)
        act = (F.silu(gate) * up).to(torch.bfloat16)
        return fp8_quantize_1x128_packed_ue8m0.reference(act)

    def is_valid(self, input: torch.Tensor) -> None:
        if input.ndim != 2 or input.dtype != torch.bfloat16 or not input.is_cuda:
            raise ValueError("input must be a 2-D CUDA bfloat16 tensor")
        if not input.is_contiguous():
            raise ValueError("input must be contiguous")
        if input.shape[0] <= 0:
            raise ValueError("input must have M > 0 rows")
        if input.shape[1] % 32 != 0:
            raise ValueError(f"input width must be a multiple of 32 (2 * 16), got {input.shape[1]}")


silu_and_mul_fp8_quantize_1x128_packed_ue8m0 = SiluAndMulFp8Quantize1x128PackedUe8m0()
