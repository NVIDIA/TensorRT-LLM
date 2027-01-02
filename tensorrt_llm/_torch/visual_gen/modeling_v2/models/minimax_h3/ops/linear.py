# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tunable cuBLASLt tactic registration for MiniMax-H3 BF16 linear projections."""

from __future__ import annotations

import os
import tempfile

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

H3_TO_OUT_N = 5376
H3_TO_OUT_K = 7168
H3_TO_OUT_MIN_ROWS = 1024
H3_TO_OUT_MAX_ROWS = 8192

_U8_CUBLASLT_BF16_OUT_FEATURES = 5376
_U8_CUBLASLT_BF16_IN_FEATURES = frozenset((7168, 14336))


def prefer_cublaslt_bf16_gemm(in_features: int, out_features: int, x: torch.Tensor) -> bool:
    """Return True when BF16 GEMM should use cuBLASLt (F.linear) instead of QuACK.

    At Ulysses-8 sharded sequence lengths (1024 <= M <= 8192, e.g. M=4720) with
    N=5376 and K in (7168, 14336), QuACK's pinned 2-CTA 256x512 tile suffers wave
    quantization on SM100 whereas cuBLASLt selects finer 384x160 / 256x240 tiles.
    """
    if (
        out_features != _U8_CUBLASLT_BF16_OUT_FEATURES
        or in_features not in _U8_CUBLASLT_BF16_IN_FEATURES
        or x.ndim < 2
        or x.shape[-1] == 0
    ):
        return False
    if x.ndim == 2:
        rows = x.shape[0]
    elif x.ndim == 3:
        rows = x.shape[0] * x.shape[1]
    else:
        rows = x.numel() // x.shape[-1]
    return H3_TO_OUT_MIN_ROWS <= rows <= H3_TO_OUT_MAX_ROWS


# SM100 cuBLASLt 2x1 2-CTA BF16 TN tactics for to_out ([M, 7168] @ [5376, 7168]^T, 0 B workspace):
#   - tile_511: nvjet_sm100_tst_256x240_64x4_2x1_2cta_v_bz_TNT (lowest energy & highest SM_min)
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


def h3_to_out_params_signature(m: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` params signature for ``to_out`` with ``m`` rows."""
    return f"tn_{H3_TO_OUT_N}_{int(m)}_{H3_TO_OUT_K}_ld_{H3_TO_OUT_K}_{H3_TO_OUT_K}_{H3_TO_OUT_N}"


def register_h3_to_out_tunable_tactic(
    m: int,
    *,
    tactic_name: str = H3_TO_OUT_DEFAULT_TACTIC,
) -> bool:
    """Pin the SM100 2x1 2-CTA cuBLASLt tactic for ``to_out`` ``(5376, m, 7168)`` via ``torch.cuda.tunable``.

    Enables TunableOp dispatch with online tuning disabled (``tuning_enable(False)``) so only
    explicitly registered ``to_out`` shapes use the pinned tactic while all other projections
    (including ``ffn_down_proj``) remain on stock ``F.linear`` with zero online tuning overhead.
    """
    global _TUNABLE_UNAVAILABLE
    rows = int(m)
    if rows < H3_TO_OUT_MIN_ROWS or rows > H3_TO_OUT_MAX_ROWS:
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
