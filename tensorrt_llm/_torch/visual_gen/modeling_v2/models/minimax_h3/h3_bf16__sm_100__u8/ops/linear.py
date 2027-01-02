# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned & tunable cuBLASLt tactic dispatch for MiniMax-H3 SM100/u8 BF16 linear projections."""

from __future__ import annotations

import torch

from tensorrt_llm._utils import get_sm_version

from ...ops.linear_tactics import gemm_bf16_tn_params_signature, register_bf16_tn_tunable_tactic
from ..kernels.cublaslt_pinned_bf16 import (
    H3_DOWN_PROJ_K,
    H3_DOWN_PROJ_N,
    H3_OUT_PROJ_K,
    H3_OUT_PROJ_N,
    cublaslt_pin_env_enabled,
    cublaslt_pinned_bf16_available,
    cublaslt_pinned_bf16_linear,
    h3_cublaslt_pin_active,
)
from ..runtime_state import ensure_u8_runtime_state

H3_TO_OUT_N = H3_OUT_PROJ_N
H3_TO_OUT_K = H3_OUT_PROJ_K
H3_TO_OUT_MIN_ROWS = 4624
H3_TO_OUT_MAX_ROWS = 4768

H3_TO_OUT_TACTIC_TILE_511 = (
    "Gemm_Cublaslt_id_66_tile_511_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_TO_OUT_TACTIC_TILE_32 = (
    "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_TO_OUT_DEFAULT_TACTIC = H3_TO_OUT_TACTIC_TILE_511

__all__ = [
    "H3_DOWN_PROJ_K",
    "H3_DOWN_PROJ_N",
    "H3_OUT_PROJ_K",
    "H3_OUT_PROJ_N",
    "H3_TO_OUT_N",
    "H3_TO_OUT_K",
    "H3_TO_OUT_MIN_ROWS",
    "H3_TO_OUT_MAX_ROWS",
    "H3_TO_OUT_TACTIC_TILE_511",
    "H3_TO_OUT_TACTIC_TILE_32",
    "H3_TO_OUT_DEFAULT_TACTIC",
    "cublaslt_pin_env_enabled",
    "cublaslt_pinned_bf16_available",
    "cublaslt_pinned_bf16_linear",
    "h3_cublaslt_pin_active",
    "get_h3_to_out_tunable_row_bounds",
    "h3_to_out_params_signature",
    "register_h3_to_out_tunable_tactic",
]


def get_h3_to_out_tunable_row_bounds() -> tuple[int, int]:
    """Return active inclusive ``(min_rows, max_rows)`` window for fallback ``tile_511`` pinning."""
    return H3_TO_OUT_MIN_ROWS, H3_TO_OUT_MAX_ROWS


def h3_to_out_params_signature(m: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` params signature for ``to_out`` with ``m`` rows."""
    return gemm_bf16_tn_params_signature(H3_TO_OUT_N, m, H3_TO_OUT_K)


def register_h3_to_out_tunable_tactic(
    m: int,
    *,
    tactic_name: str = H3_TO_OUT_DEFAULT_TACTIC,
) -> bool:
    """Fallback TunableOp pinning for ``to_out`` when direct cuBLASLt pinning is inactive."""
    if h3_cublaslt_pin_active(H3_TO_OUT_K, H3_TO_OUT_N):
        return False
    rows = int(m)
    min_rows, max_rows = get_h3_to_out_tunable_row_bounds()
    if rows < min_rows or rows > max_rows:
        return False
    state = ensure_u8_runtime_state()
    if rows in state.registered_to_out_rows:
        return True
    if not torch.cuda.is_available() or get_sm_version() != 100:
        return False
    ok = register_bf16_tn_tunable_tactic(
        H3_TO_OUT_N,
        rows,
        H3_TO_OUT_K,
        tactic_name=tactic_name,
        first_init=not state.registered_to_out_rows,
        label="H3ToOutTunable",
        state=state,
    )
    if ok:
        state.registered_to_out_rows.add(rows)
    return ok
