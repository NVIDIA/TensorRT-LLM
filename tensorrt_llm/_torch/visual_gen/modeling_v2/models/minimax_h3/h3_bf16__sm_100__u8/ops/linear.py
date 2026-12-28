# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned & tunable cuBLASLt tactic dispatch for MiniMax-H3 BF16 linear projections."""

from __future__ import annotations

import os
import tempfile

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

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

H3_TO_OUT_N = H3_OUT_PROJ_N
H3_TO_OUT_K = H3_OUT_PROJ_K
# Empirically calibrated GB200 SM100 window for legacy TunableOp tile_511 fallback
# (used only when direct cuBLASLt pinning is disabled via H3_CUBLASLT_PIN_OUT=0 or uncalibrated):
#   - M <= 4608: stock cuBLAS (220..256 us) beats tile_511 (263..289 us) by 23..62 us/block.
#   - M in [4624, 4768]: tile_511 (242..275 us) beats stock cuBLAS (262..318 us).
#   - M >= 4784: stock cuBLAS (~279 us) beats tile_511 (~359 us, +77..87 us/block cliff).
H3_TO_OUT_MIN_ROWS = 4624
H3_TO_OUT_MAX_ROWS = 4768

# SM100 cuBLASLt 2x1 2-CTA BF16 TN tactics for to_out ([M, 7168] @ [5376, 7168]^T, 0 B workspace):
#   - tile_511: nvjet_sm100_tst_256x240_64x4_2x1_2cta_v_bz_TNT (legacy combine-v5 pinned fallback)
#   - tile_32:  nvjet_sm100_tst_128x192_64x7_2x1_2cta_v_bz_TNT (proven SM100 fallback)
H3_TO_OUT_TACTIC_TILE_511 = (
    "Gemm_Cublaslt_id_66_tile_511_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_TO_OUT_TACTIC_TILE_32 = (
    "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3"
)
H3_TO_OUT_DEFAULT_TACTIC = H3_TO_OUT_TACTIC_TILE_511

_REGISTERED_TO_OUT_ROWS: set[int] = set()
_TUNABLE_UNAVAILABLE = False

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
    """Return active inclusive ``(min_rows, max_rows)`` window where legacy ``tile_511`` is pinned."""
    raw_min = os.environ.get("H3_TO_OUT_TUNABLE_MIN_M", "").strip()
    raw_max = os.environ.get("H3_TO_OUT_TUNABLE_MAX_M", "").strip()
    lo = int(raw_min) if raw_min else H3_TO_OUT_MIN_ROWS
    hi = int(raw_max) if raw_max else H3_TO_OUT_MAX_ROWS
    return lo, hi


def h3_to_out_params_signature(m: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` params signature for ``to_out`` with ``m`` rows."""
    return f"tn_{H3_TO_OUT_N}_{int(m)}_{H3_TO_OUT_K}_ld_{H3_TO_OUT_K}_{H3_TO_OUT_K}_{H3_TO_OUT_N}"


def register_h3_to_out_tunable_tactic(
    m: int,
    *,
    tactic_name: str = H3_TO_OUT_DEFAULT_TACTIC,
) -> bool:
    """Legacy TunableOp fallback for ``to_out`` ``(5376, m, 7168)`` when direct cuBLASLt pinning is inactive.

    When direct ``cuBLASLt`` tactic pinning (``cublaslt_pinned_bf16``) is active for ``to_out``,
    this function is a no-op returning ``False`` so process-global ``torch.cuda.tunable`` dispatch
    is never turned on. When ``H3_CUBLASLT_PIN_OUT=0`` or no calibrated ``out_proj`` tactic table is
    loaded, it preserves the exact ``combine-v5`` ``tile_511`` window behavior.
    """
    global _TUNABLE_UNAVAILABLE
    if h3_cublaslt_pin_active(H3_TO_OUT_K, H3_TO_OUT_N):
        return False
    rows = int(m)
    min_rows, max_rows = get_h3_to_out_tunable_row_bounds()
    if rows < min_rows or rows > max_rows:
        return False
    if rows in _REGISTERED_TO_OUT_ROWS:
        return True
    if _TUNABLE_UNAVAILABLE or not torch.cuda.is_available() or get_sm_version() < 100:
        return False
    tun = getattr(torch.cuda, "tunable", None)
    if tun is None or not hasattr(tun, "read_file") or not hasattr(tun, "get_validators"):
        _TUNABLE_UNAVAILABLE = True
        return False
    try:
        # Disable online tuning before enabling TunableOp so unregistered shapes stay on
        # stock F.linear and no tunableop_results*.csv files are created on disk.
        tun.tuning_enable(False)
        tun.enable(True)
        validators = tun.get_validators()
        val_items = validators.items() if isinstance(validators, dict) else validators
        lines = [f"Validator,{k},{v}" for k, v in val_items]
        lines.append(
            f"GemmTunableOp_BFloat16_TN,{h3_to_out_params_signature(rows)},{tactic_name},0.1"
        )
        fd, tmp_path = tempfile.mkstemp(prefix="h3_to_out_tunable_", suffix=".csv")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            # Point TunableOp away from any stale tunableop_results*.csv in CWD BEFORE
            # initializing TuningResultsManager (first-entry-wins try_emplace in Tunable.cpp).
            first_init = not _REGISTERED_TO_OUT_ROWS
            if first_init and hasattr(tun, "set_filename"):
                tun.set_filename(tmp_path, False)
            res = tun.read_file(tmp_path)
            ok = res is not False
            if first_init and hasattr(tun, "get_results"):
                tun.get_results()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if ok:
            _REGISTERED_TO_OUT_ROWS.add(rows)
            logger.info(
                f"H3ToOutTunable: registered {tactic_name} for M={rows} "
                f"(N={H3_TO_OUT_N}, K={H3_TO_OUT_K})."
            )
            return True
        logger.warning(f"H3ToOutTunable: read_file rejected tactic for M={rows}; using stock BLAS.")
        return False
    except Exception as exc:  # noqa: BLE001
        _TUNABLE_UNAVAILABLE = True
        logger.warning(
            f"H3ToOutTunable: unavailable ({type(exc).__name__}: {exc}); using stock BLAS."
        )
        return False
