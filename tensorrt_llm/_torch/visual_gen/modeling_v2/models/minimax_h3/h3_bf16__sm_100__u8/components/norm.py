# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import torch
from torch import nn

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm

from .dense_attention import pre_refiner_opt_enabled


def _fused_per_head_rmsnorm_enabled() -> bool:
    """Opt-in FlashInfer PerHeadRMSNorm (disabled by default to preserve bit-exact
    Q/K normalization parity with baseline PyTorch FP32 rsqrt on butterfly-sensitive prompts)."""
    if not pre_refiner_opt_enabled():
        return False
    raw = os.environ.get("H3_ENABLE_REFINER_FUSED_QKNORM")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


class PerHeadRMSNorm(nn.Module):
    allreduce = None
    use_gemma = False

    def __init__(
        self, *, hidden_size: int, eps: float, dtype: torch.dtype, has_weights: bool = True
    ) -> None:
        super().__init__()
        self.variance_epsilon = eps
        weight = torch.ones(hidden_size, dtype=dtype)
        if has_weights:
            self.weight = nn.Parameter(weight)
        else:
            self.register_buffer("weight", weight, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            IS_FLASHINFER_AVAILABLE
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and self.weight.dtype == x.dtype
            and x.numel() > 0
            and not torch.compiler.is_compiling()
            and _fused_per_head_rmsnorm_enabled()
        ):
            shape = x.shape
            x_2d = x.reshape(-1, shape[-1])
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            return flashinfer_rmsnorm(x_2d, self.weight, self.variance_epsilon).view(shape)
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * normed.to(x.dtype)


class RMSNorm(PerHeadRMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if IS_FLASHINFER_AVAILABLE and x.dtype in (torch.float16, torch.bfloat16):
            return flashinfer_rmsnorm(x, self.weight, self.variance_epsilon)
        return super().forward(x)
