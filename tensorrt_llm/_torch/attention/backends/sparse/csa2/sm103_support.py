# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared per-device SM103 capability gate and escape hatch for CSA2 kernels."""

from __future__ import annotations

import os

import torch

#: Set to ``1``/``true`` to disable all SM103 CSA2 fast paths and fall back to upstream kernels.
DISABLE_SM103_INDEXER_ENV = "TRTLLM_CSA2_DISABLE_SM103_INDEXER"

# One cached ``(op_object, supported)`` entry per ``(op_name, device_index)`` so dispatch
# does an O(1) dict lookup without repeated Torch op or ``cudaGetDevice`` overhead, while
# monkeypatching ``torch.ops.trtllm.<op_name>`` in tests bypasses the cache.
_NATIVE_SUPPORT_CACHE: dict[tuple[str, int], tuple[object, bool]] = {}
_SM103_DEVICE_CACHE: dict[int, bool] = {}


def sm103_indexer_disabled() -> bool:
    """Whether the operator escape hatch disables SM103 CSA2 fast paths."""
    return os.environ.get(DISABLE_SM103_INDEXER_ENV, "0").strip().lower() in ("1", "true", "yes")


def _resolve_device_index(device: torch.device | int | None) -> int | None:
    if device is None:
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return device
    if device.type != "cuda":
        return None
    if device.index is not None:
        return int(device.index)
    return int(torch.cuda.current_device()) if torch.cuda.is_available() else None


def is_sm103_device(device: torch.device | int | None = None) -> bool:
    """Whether ``device`` is an SM103 GPU (cached per device index) and SM103 paths are enabled."""
    if device is None:
        from tensorrt_llm._utils import get_sm_version

        if get_sm_version() != 103:
            return False
        return not sm103_indexer_disabled()
    dev_idx = _resolve_device_index(device)
    if dev_idx is None:
        return False
    cached = _SM103_DEVICE_CACHE.get(dev_idx)
    if cached is None:
        try:
            cached = torch.cuda.get_device_capability(dev_idx) == (10, 3)
        except (RuntimeError, AssertionError):
            return False
        _SM103_DEVICE_CACHE[dev_idx] = cached
    return cached and not sm103_indexer_disabled()


def sm103_op_supported(op_name: str, device: torch.device | int | None = None) -> bool:
    """Whether a native SM103 CSA2 Torch op is compiled and supported on ``device``."""
    if sm103_indexer_disabled():
        return False
    op = getattr(torch.ops.trtllm, op_name, None)
    if op is None:
        return False
    dev_idx = _resolve_device_index(device)
    if dev_idx is None:
        return False
    key = (op_name, dev_idx)
    entry = _NATIVE_SUPPORT_CACHE.get(key)
    if entry is not None and entry[0] is op:
        ok = entry[1]
    else:
        try:
            with torch.cuda.device(dev_idx):
                ok = bool(op())
        except (RuntimeError, AssertionError):
            return False
        _NATIVE_SUPPORT_CACHE[key] = (op, ok)
    return ok and not sm103_indexer_disabled()


def sm103_ob_supported(device: torch.device) -> bool:
    """The two-tile O-A and deferred O-B path share the CSA2 opt-out."""
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    return get_env_enable_pdl() and sm103_op_supported("mhc_sm103_supported", device)


def sm103_indexer_supported(device: torch.device | int | None = None) -> bool:
    """Whether native SM103 CSA2 indexer Torch ops are compiled and supported on ``device``."""
    return sm103_op_supported("csa2_indexer_sm103_supported", device)


def sm103_aux_supported(device: torch.device | int | None = None) -> bool:
    """Whether native SM103 CSA2 auxiliary Torch ops are compiled and supported on ``device``."""
    return sm103_op_supported("csa2_aux_sm103_supported", device)
