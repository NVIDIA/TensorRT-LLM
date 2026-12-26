# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GPUs the Nemotron Shortcut targets serve."""

from __future__ import annotations

from typing import Any

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch

SM_90 = (9, 0)
SM_100 = (10, 0)
SM_103 = (10, 3)
SM_107 = (10, 7)

#: Compute capabilities routing and the targets admit.
SERVED = frozenset({SM_90, SM_100, SM_103, SM_107})
#: `ARCHS` of op entries shared across every served GPU.
SERVED_ARCHS = frozenset({Arch.SM_90, Arch.SM_100, Arch.SM_103, Arch.SM_107})
#: Integer SM versions (`major * 10 + minor`) served by the family.
SERVED_SMS = tuple(major * 10 + minor for major, minor in sorted(SERVED))
#: Compute capabilities served by native SM10x (Blackwell and Rubin) targets and ops.
SM10X = frozenset({SM_100, SM_103, SM_107})
#: `ARCHS` of op entries requiring SM10x hardware instructions.
SM10X_ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
#: Integer SM versions for native SM10x targets.
SM10X_SMS = tuple(major * 10 + minor for major, minor in sorted(SM10X))
#: Integer SM versions that can serve the BF16 checkpoint on four GPUs (with >= 256 GiB each).
BF16_FOUR_RANK_SMS = (103, 107)
#: Minimum per-GPU memory (GiB) for full SM103 layouts (BF16 on 4 GPUs, MXFP8 on 2+, NVFP4 on 1+).
#: B200/GB200 and 165 GiB VR200 samples sit below; GB300 and 288 GB VR200 sit above.
MIN_FULL_LAYOUT_GIB = 256
#: Minimum per-GPU memory (GiB) for full SM90 layouts (BF16 on 8 GPUs, MXFP8/NVFP4 on 4 GPUs).
#: H100, H100 NVL, and H20 sit below; H200 sits above.
MIN_SM90_FULL_LAYOUT_GIB = 100


def device_memory_gib() -> float | None:
    """Return the active CUDA device memory in GiB, or None when CUDA is unavailable."""
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30


def _format_names(capabilities: frozenset[tuple[int, int]]) -> str:
    names = [f"SM{major * 10 + minor}" for major, minor in sorted(capabilities)]
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} or {names[-1]}"


def served(capability: tuple[int, int]) -> bool:
    """Whether `capability` (a `torch.cuda.get_device_capability` pair) is a GPU the family
    serves."""
    return tuple(capability) in SERVED


def served_names() -> str:
    """The served GPUs formatted for error and skip messages."""
    return _format_names(SERVED)


def sm10x_served(capability: tuple[int, int]) -> bool:
    """Whether `capability` is an SM10x (Blackwell or Rubin) GPU served by the family."""
    return tuple(capability) in SM10X


def sm10x_names() -> str:
    """The SM10x GPUs formatted for error and skip messages."""
    return _format_names(SM10X)


def is_sm100_or_sm103(device: Any = None) -> bool:
    """Return whether the active CUDA device is SM100 or SM103."""
    if not torch.cuda.is_available():
        return False
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    try:
        cap = (
            torch.cuda.get_device_capability(device)
            if device is not None
            else torch.cuda.get_device_capability()
        )
    except (AttributeError, RuntimeError, ValueError):
        return False
    return cap in (SM_100, SM_103)


def is_sm10x(device: Any = None) -> bool:
    """Return whether the active CUDA device is SM100, SM103, or SM107."""
    if not torch.cuda.is_available():
        return False
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    try:
        cap = (
            torch.cuda.get_device_capability(device)
            if device is not None
            else torch.cuda.get_device_capability()
        )
    except (AttributeError, RuntimeError, ValueError):
        return False
    return tuple(cap) in SM10X


_SM107_CACHE: dict[int, bool] = {}


def is_sm107(device: Any = None) -> bool:
    """Return whether the given or active CUDA device is Rubin (SM107)."""
    if not torch.cuda.is_available():
        return False
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        idx = device.index if device.index is not None else torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        idx = torch.cuda.current_device()
    ok = _SM107_CACHE.get(idx)
    if ok is None:
        try:
            ok = tuple(torch.cuda.get_device_capability(idx)) == SM_107
        except (AttributeError, RuntimeError, ValueError):
            return False
        _SM107_CACHE[idx] = ok
    return ok
