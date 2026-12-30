# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-local operations for Step-5 multi-token prediction."""

from .draft import (
    mtp_add_residual,
    mtp_bf16_projection,
    mtp_embed_dual_norm_concat,
    mtp_fp8_gemv,
    mtp_init_res_norm,
)
from .store import Step5StoreFold, mtp3_store

__all__ = [
    "Step5StoreFold",
    "mtp3_store",
    "mtp_add_residual",
    "mtp_bf16_projection",
    "mtp_embed_dual_norm_concat",
    "mtp_fp8_gemv",
    "mtp_init_res_norm",
]
