# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SM103 cuBLASLt candidate for unfused CSA2 MXFP8 Q-B projections."""

import torch

from ..autotuner import OptimizationProfile, TunableRunner


def supports_cublaslt_qb(act: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether these matrices have the supported SM103 Q-B geometry."""
    return (
        act.is_cuda
        and act.ndim == 2
        and weight.shape == (32768, 1280)
        and act.shape[1] == 1280
        and 4096 <= act.shape[0] <= 16384
        and act.shape[0] % 128 == 0
        and torch.cuda.get_device_capability(act.device) == (10, 3)
    )


class CuBLASLtMXFP8GemmRunner(TunableRunner):
    """Expose PyTorch's VEC32 cuBLASLt path as a persistent AutoTuner tactic."""

    def __init__(self, output_dtype: torch.dtype) -> None:
        self.output_dtype = output_dtype

    def unique_id(self) -> tuple[torch.dtype]:
        return (self.output_dtype,)

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        act, act_scale, weight, weight_scale = inputs
        if (
            self.output_dtype == torch.bfloat16
            and supports_cublaslt_qb(act, weight)
            and act.dtype == weight.dtype == torch.float8_e4m3fn
            and act_scale.dtype == weight_scale.dtype == torch.uint8
            and act_scale.numel() == act.numel() // 32
            and weight_scale.numel() == weight.numel() // 32
            and all(t.device == act.device and t.is_contiguous() for t in inputs)
        ):
            return [0]
        return []

    def forward(self, inputs: list[torch.Tensor], tactic: int = -1) -> torch.Tensor:
        act, act_scale, weight, weight_scale = inputs
        return torch._scaled_mm(
            act,
            weight.T,
            act_scale.view(torch.float8_e8m0fnu),
            weight_scale.view(torch.float8_e8m0fnu),
            out_dtype=self.output_dtype,
            use_fast_accum=False,
        )
