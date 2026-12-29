# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared PyTorch TunableOp cuBLASLt tactic registration and state-restoration helpers."""

from __future__ import annotations

import contextlib
import os
import tempfile
from typing import Any

import torch

from tensorrt_llm.logger import logger

TunableSnapshot = tuple[bool, bool, str | None]


def snapshot_tunable_state(tun: Any) -> TunableSnapshot:
    """Capture current process-wide ``torch.cuda.tunable`` flags and filename."""
    prev_enabled = bool(tun.is_enabled()) if hasattr(tun, "is_enabled") else False
    prev_tuning = bool(tun.tuning_is_enabled()) if hasattr(tun, "tuning_is_enabled") else False
    prev_filename: str | None = None
    if hasattr(tun, "get_filename"):
        with contextlib.suppress(RuntimeError, OSError, ValueError):
            prev_filename = str(tun.get_filename())
    return (prev_enabled, prev_tuning, prev_filename)


def restore_tunable_state(snapshot: TunableSnapshot | None) -> None:
    """Restore ``torch.cuda.tunable`` flags and filename captured by ``snapshot_tunable_state``."""
    if snapshot is None:
        return
    tun = getattr(torch.cuda, "tunable", None)
    if tun is None:
        return
    prev_enabled, prev_tuning, prev_filename = snapshot
    if prev_filename is not None and hasattr(tun, "set_filename"):
        with contextlib.suppress(RuntimeError, OSError, ValueError):
            tun.set_filename(prev_filename, False)
    if hasattr(tun, "tuning_enable"):
        with contextlib.suppress(RuntimeError, OSError, ValueError):
            tun.tuning_enable(prev_tuning)
    if hasattr(tun, "enable"):
        with contextlib.suppress(RuntimeError, OSError, ValueError):
            tun.enable(prev_enabled)


def gemm_bf16_tn_params_signature(n: int, m: int, k: int) -> str:
    """Return PyTorch ``GemmTunableOp_BFloat16_TN`` parameter signature for ``(n, m, k)``."""
    n_i, m_i, k_i = int(n), int(m), int(k)
    return f"tn_{n_i}_{m_i}_{k_i}_ld_{k_i}_{k_i}_{n_i}"


def register_tunable_tactic_entry(
    op_cls: str,
    params_signature: str,
    *,
    tactic_name: str,
    first_init: bool,
    label: str,
    state: Any | None = None,
) -> bool:
    """Register one cuBLASLt tactic entry in ``torch.cuda.tunable`` and record prior state."""
    tun = getattr(torch.cuda, "tunable", None)
    if tun is None or not hasattr(tun, "read_file") or not hasattr(tun, "get_validators"):
        return False
    try:
        prev_snapshot = snapshot_tunable_state(tun)
        if state is not None and getattr(state, "prev_tunable_state", None) is None:
            state.prev_tunable_state = prev_snapshot
        prev_filename = prev_snapshot[2]
        tun.tuning_enable(False)
        tun.enable(True)
        validators = tun.get_validators()
        val_items = validators.items() if isinstance(validators, dict) else validators
        lines = [f"Validator,{vk},{vv}" for vk, vv in val_items]
        lines.append(f"{op_cls},{params_signature},{tactic_name},0.1")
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
            if first_init and prev_filename is not None and hasattr(tun, "set_filename"):
                with contextlib.suppress(RuntimeError, OSError, ValueError):
                    tun.set_filename(prev_filename, False)
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
        if ok:
            logger.info(f"{label}: registered {op_cls} {tactic_name} ({params_signature}).")
            return True
        logger.warning(
            f"{label}: read_file rejected {op_cls} {tactic_name} ({params_signature}); using stock BLAS."
        )
        return False
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(f"{label}: unavailable ({type(exc).__name__}: {exc}); using stock BLAS.")
        return False


def register_bf16_tn_tunable_tactic(
    n: int,
    m: int,
    k: int,
    *,
    tactic_name: str,
    first_init: bool,
    label: str,
    state: Any | None = None,
) -> bool:
    """Register one SM100 cuBLASLt BF16 TN tactic in PyTorch ``torch.cuda.tunable``."""
    return register_tunable_tactic_entry(
        "GemmTunableOp_BFloat16_TN",
        gemm_bf16_tn_params_signature(n, m, k),
        tactic_name=tactic_name,
        first_init=first_init,
        label=label,
        state=state,
    )


__all__ = [
    "TunableSnapshot",
    "gemm_bf16_tn_params_signature",
    "register_bf16_tn_tunable_tactic",
    "register_tunable_tactic_entry",
    "restore_tunable_state",
    "snapshot_tunable_state",
]
