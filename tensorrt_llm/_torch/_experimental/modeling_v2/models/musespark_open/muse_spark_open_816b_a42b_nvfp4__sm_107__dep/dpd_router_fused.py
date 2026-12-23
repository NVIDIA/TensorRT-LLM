# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Fused decode router (off in this build, ``ENABLED``): the decode router of 16..128 rows on the BF16x3 CuTe
router GEMM (``cute_dsl_kernels.blackwell.bf16x3_router_gemm``, the one the built-in router takes above 128 rows with
``_bf16x3_router_enabled``), instead of the built-in TF32x3 Triton tensor-core kernel + separate reduce.

Numerics: the FP32 weight is split exactly into three BF16 limbs in-kernel and the BF16 input is exact, so every product is
the exact FP32 product; accumulation is FP32 (split-K partials + a Triton sum). It is the FP32 router GEMM up to summation
order (order-only vs the model's FP32 router definition, which the >128-row path already serves), and strictly closer to it
than the TF32x3 path it replaces.
Not bitwise the built-in <= 128-row logits.
"""

from __future__ import annotations

from typing import Optional

import torch

ENABLED = False
MIN_ROWS = 16
MAX_ROWS = 128
_ANNOUNCED = set()


def enabled() -> bool:
    return ENABLED


def router_logits(moe, hidden_states) -> Optional[torch.Tensor]:
    """BF16x3 logits x the metap multiplier, or None (the caller runs the built-in path)."""
    weight = getattr(getattr(moe, "router", None), "weight", None)
    if not (
        weight is not None
        and not torch.compiler.is_compiling()
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 2
        and MIN_ROWS <= hidden_states.shape[0] <= MAX_ROWS
        and hidden_states.shape[1] == 8192
        and hidden_states.is_contiguous()
        and weight.device == hidden_states.device
        and weight.dtype == torch.float32
        and tuple(weight.shape) == (256, 8192)
        and weight.is_contiguous()
    ):
        return None
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.bf16x3_router_gemm import bf16x3_router_gemm

    rows = hidden_states.shape[0]
    if rows not in _ANNOUNCED:
        _ANNOUNCED.add(rows)
        from tensorrt_llm.logger import logger

        logger.info(
            f"[musespark_open dep] dpd_router_bf16x3: {rows}-row decode router on the BF16x3 CuTe GEMM"
        )
    return bf16x3_router_gemm(hidden_states, weight, min_split_k=4) * moe.metap_multiplier
