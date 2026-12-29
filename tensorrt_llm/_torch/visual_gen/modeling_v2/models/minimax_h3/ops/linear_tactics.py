# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared PyTorch TunableOp BF16 TN cuBLASLt tactic registration helper."""

from __future__ import annotations

import os
import tempfile

import torch

from tensorrt_llm.logger import logger


def gemm_bf16_tn_params_signature(n: int, m: int, k: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` parameter signature for ``(n, m, k)``."""
    n_i, m_i, k_i = int(n), int(m), int(k)
    return f"tn_{n_i}_{m_i}_{k_i}_ld_{k_i}_{k_i}_{n_i}"


def register_bf16_tn_tunable_tactic(
    n: int,
    m: int,
    k: int,
    *,
    tactic_name: str,
    first_init: bool,
    label: str,
) -> bool:
    """Register one SM100 cuBLASLt BF16 TN tactic in PyTorch ``torch.cuda.tunable``."""
    n_i, rows, k_i = int(n), int(m), int(k)
    tun = getattr(torch.cuda, "tunable", None)
    if tun is None or not hasattr(tun, "read_file") or not hasattr(tun, "get_validators"):
        return False
    try:
        tun.tuning_enable(False)
        tun.enable(True)
        validators = tun.get_validators()
        val_items = validators.items() if isinstance(validators, dict) else validators
        lines = [f"Validator,{vk},{vv}" for vk, vv in val_items]
        lines.append(
            f"GemmTunableOp_BFloat16_TN,{gemm_bf16_tn_params_signature(n_i, rows, k_i)},{tactic_name},0.1"
        )
        fd, tmp_path = tempfile.mkstemp(prefix="h3_gemm_tunable_", suffix=".csv")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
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
            logger.info(f"{label}: registered {tactic_name} for M={rows} (N={n_i}, K={k_i}).")
            return True
        logger.warning(
            f"{label}: read_file rejected tactic {tactic_name} for M={rows} "
            f"(N={n_i}, K={k_i}); using stock BLAS."
        )
        return False
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(f"{label}: unavailable ({type(exc).__name__}: {exc}); using stock BLAS.")
        return False


__all__ = ["gemm_bf16_tn_params_signature", "register_bf16_tn_tunable_tactic"]
