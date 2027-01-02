# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for FlashInfer CuTe-DSL NVFP4 GEMM with PDL support."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

try:
    from flashinfer.gemm import mm_fp4 as _fi_mm_fp4
except ImportError:
    _fi_mm_fp4 = None

_ENABLE_PDL = bool(get_env_enable_pdl())
_FI_DEVICE_SUPPORTED: dict[int, bool] = {}


def nvfp4_fi_gemm_device_supported(device: torch.device) -> bool:
    """Return True when the FlashInfer CuTe-DSL NVFP4 GEMM provider supports ``device``."""
    if _fi_mm_fp4 is None or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    supported = _FI_DEVICE_SUPPORTED.get(idx)
    if supported is None:
        supported = torch.cuda.get_device_capability(idx) in ((10, 0), (10, 3))
        _FI_DEVICE_SUPPORTED[idx] = supported
    return supported


def nvfp4_fi_gemm_supported(
    packed: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    block_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    device_supported: bool | None = None,
) -> bool:
    """Return True when the FlashInfer CuTe-DSL NVFP4 GEMM path supports this shape."""
    if out_dtype != torch.bfloat16 or not packed.is_cuda:
        return False
    if device_supported is None:
        if not nvfp4_fi_gemm_device_supported(packed.device):
            return False
    elif not device_supported:
        return False
    m, half_k = packed.shape
    padded_n = weight.shape[0]
    if m == 0 or half_k % 16 != 0 or padded_n % 128 != 0:
        return False
    sf_k = half_k // 8
    padded_m = ((m + 127) // 128) * 128
    return scales.numel() == padded_m * sf_k and block_scales.numel() == padded_n * sf_k


class Nvfp4FiGemm(OpWrapper):
    """Run FlashInfer CuTe-DSL NVFP4 GEMM with PDL on pre-quantized E2M1 activations."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="decode NVFP4 projection using FlashInfer CuTe-DSL GEMM",
            spec=dict(rows=32, in_features=256, out_features=256),
        ),
        Cell(
            why="prefill NVFP4 projection with non-128-multiple row count",
            spec=dict(rows=135, in_features=512, out_features=256),
        ),
    )

    def __call__(
        self,
        packed: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        block_scales: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        enable_pdl: bool | None = None,
        device_supported: bool | None = None,
    ) -> torch.Tensor:
        if packed.shape[0] == 0:
            return packed.new_empty((0, weight.shape[0]), dtype=out_dtype)
        if nvfp4_fi_gemm_supported(
            packed,
            weight,
            scales,
            block_scales,
            out_dtype,
            device_supported=device_supported,
        ):
            half_k = packed.shape[1]
            padded_n = weight.shape[0]
            sf_k = half_k // 8
            pdl = _ENABLE_PDL if enable_pdl is None else bool(enable_pdl)
            return _fi_mm_fp4(
                packed,
                weight.t(),
                scales.view(torch.float8_e4m3fn).view(-1, sf_k),
                block_scales.view(torch.float8_e4m3fn).view(padded_n, sf_k).t(),
                alpha,
                out_dtype,
                block_size=16,
                use_8x4_sf_layout=False,
                backend="cute-dsl",
                use_nvfp4=True,
                enable_pdl=pdl,
            )
        return nvfp4_gemm(packed, weight, scales, block_scales, alpha, out_dtype)

    def reference(
        self,
        packed: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        block_scales: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        enable_pdl: bool | None = None,
        device_supported: bool | None = None,
    ) -> torch.Tensor:
        del enable_pdl, device_supported
        return nvfp4_gemm.reference(packed, weight, scales, block_scales, alpha, out_dtype)

    def is_valid(
        self,
        packed: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        block_scales: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        enable_pdl: bool | None = None,
        device_supported: bool | None = None,
    ) -> None:
        del enable_pdl, device_supported
        nvfp4_gemm.is_valid(packed, weight, scales, block_scales, alpha, out_dtype)


nvfp4_fi_gemm = Nvfp4FiGemm()
