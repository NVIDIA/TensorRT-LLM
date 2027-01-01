# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for SM107 pre-quantized NVFP4 GEMM + ClampedReLU2 + NVFP4 quantization."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

from ...kernels.dense import act_quant
from ...kernels.gemm import nvfp4_low_m as nlm
from ...kernels.gemm.nvfp4_preq_relu2_quant import (
    nvfp4_preq_relu2_quant,
    supports_relu2_clamp,
    tuned_nvfp4_preq_relu2_quant,
)
from ..activation.clamped_relu2_nvfp4 import clamped_relu2_nvfp4


class Nvfp4PreqRelu2QuantGemm(OpWrapper):
    """Fuse low-M NVFP4 projection, clamped ReLU2, and 128x4 swizzled NVFP4 quantization."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="single-token decode fused up_proj + ClampedReLU2 + NVFP4 quant on SM107",
            spec=dict(rows=1, in_features=512, out_features=256, clamp=7.0),
        ),
        Cell(
            why="16-row MTP decode fused up_proj + ClampedReLU2 + NVFP4 quant on SM107",
            spec=dict(rows=16, in_features=512, out_features=256, clamp=7.0),
        ),
    )

    def __call__(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        out_inv_scale: torch.Tensor,
        clamp: float,
        *,
        tuned: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        rows = x_q.shape[0]
        if rows == 0 and weight.shape[0] > 0 and weight.shape[0] % 128 == 0:
            return act_quant.alloc_nvfp4(0, weight.shape[0], x_q.device)
        if tuned:
            plan = SimpleNamespace(
                kind=act_quant.NVFP4,
                scale=out_inv_scale,
                wants=lambda _r: True,
            )
            return tuned_nvfp4_preq_relu2_quant(x_q, x_sf, weight, weight_scale, alpha, clamp, plan)
        return nvfp4_preq_relu2_quant(
            x_q, x_sf, weight, weight_scale, alpha, out_inv_scale.reshape(1), clamp
        )

    def reference(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        out_inv_scale: torch.Tensor,
        clamp: float,
        *,
        tuned: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del tuned
        bf16_up = nvfp4_gemm.reference(x_q, weight, x_sf, weight_scale, alpha, torch.bfloat16)
        _, q_data, q_sf = clamped_relu2_nvfp4.reference(bf16_up, clamp, out_inv_scale)
        return q_data, q_sf

    def is_valid(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        out_inv_scale: torch.Tensor,
        clamp: float,
        *,
        tuned: bool = True,
    ) -> None:
        del tuned
        assert x_q.is_cuda and x_q.ndim == 2 and x_q.dtype == torch.uint8 and x_q.is_contiguous(), (
            "x_q must be a contiguous 2-D CUDA uint8 tensor"
        )
        rows = x_q.shape[0]
        k = x_q.shape[1] * 2
        nlm.validate_weight_and_scales(weight, weight_scale, alpha, x_q.device, k)
        n_pad = weight.shape[0]
        tk = nlm.tile_k_for(k)
        sf_min = act_quant.padded_rows(rows) * act_quant.padded_scale_cols(k)
        assert (
            x_sf.device == x_q.device
            and x_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            and x_sf.is_contiguous()
            and x_sf.numel() >= sf_min
            and (x_q.data_ptr() | x_sf.data_ptr()) % 16 == 0
        ), "x_q and its padded, contiguous NVFP4 scales must be 16-byte aligned"
        assert (
            out_inv_scale.device == x_q.device
            and out_inv_scale.dtype == torch.float32
            and out_inv_scale.numel() == 1
        ), "out_inv_scale must be one FP32 value on the input device"
        assert n_pad > 0 and n_pad % nlm.TILE_M == 0 and k > 0 and k % tk == 0
        if not rows:
            return
        assert x_q.device.index == torch.cuda.current_device(), "x_q must use the current device"
        assert nlm.supported(n_pad, k, rows, tk), "unsupported NVFP4 low-M shape"
        assert supports_relu2_clamp(clamp, x_q.device), (
            "clamp must be finite, positive and exact for BF16"
        )


nvfp4_preq_relu2_quant_gemm = Nvfp4PreqRelu2QuantGemm()
__all__ = ["Nvfp4PreqRelu2QuantGemm", "nvfp4_preq_relu2_quant_gemm"]
