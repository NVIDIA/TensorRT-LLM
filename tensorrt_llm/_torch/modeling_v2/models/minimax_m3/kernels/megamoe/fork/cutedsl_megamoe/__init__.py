# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/cute_dsl_kernels/cutedsl_megamoe/__init__.py@0d95ec46cc

"""Exported MegaMoE KernelClass entry points (SM107 only: the fork serves the SM107 DEP targets)."""

from .kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (
    BlockScaledSwapAbMegaMoeKernel as RubinInferenceMegaMoE,
)
from .kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel_gen_specialized import (
    BlockScaledSwapAbGenphaseMoeKernel as RubinInferenceGenphaseMegaMoE,
)

__all__ = [
    "RubinInferenceGenphaseMegaMoE",
    "RubinInferenceMegaMoE",
]
