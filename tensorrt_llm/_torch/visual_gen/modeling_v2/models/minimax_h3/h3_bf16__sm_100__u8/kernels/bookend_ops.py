# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 8-GPU (Ulysses=8) SM100 BF16 ragged-delegation / direct-P2P path.

"""Pre-denoise bookend optimization helpers for MiniMax-H3 (``H3TargetPolicy.default_pre_denoise_opt``).

Active helpers retained for ``H3Bf16Sm100U8Pipeline`` (strictly OFF under ``DEFAULT_TARGET_POLICY``):
- expanded untimed startup CUDACachingAllocator + pinned-host + FlashInfer
  workspace pre-warm (``prewarm_pre_denoise_pools``), post-warmup pool refresh, opt-in batched pinned
  and short-sequence TokenRefiner SDPA bypass
  (``pre_refiner_fast_sdpa_enabled`` / ``pre_refiner_sdpa_max_seq``).
"""

from __future__ import annotations

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger as _TLLM_LOGGER

from ..ops.target_policy import get_target_policy


def pre_denoise_opt_enabled() -> bool:
    return bool(get_target_policy().default_pre_denoise_opt)


def pre_refiner_fast_sdpa_enabled() -> bool:
    return pre_denoise_opt_enabled()


def pre_short_sdpa_enabled() -> bool:
    return pre_denoise_opt_enabled()


def pre_refiner_sdpa_max_seq() -> int:
    return 512


def pre_pool_prewarm_enabled() -> bool:
    return pre_denoise_opt_enabled()


def pre_post_warmup_pool_refresh_enabled() -> bool:
    return pre_denoise_opt_enabled()


def pre_scratch_reserve_sizes() -> tuple[int, ...]:
    """Expanded simultaneous CUDACachingAllocator segments touched during untimed warmup."""
    kib = 1024
    mib = 1024 * 1024
    return (
        256 * kib,
        256 * kib,
        256 * kib,
        256 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        512 * kib,
        1 * mib,
        1 * mib,
        1 * mib,
        1 * mib,
        2 * mib,
        4 * mib,
        8 * mib,
        16 * mib,
        20 * mib,
        20 * mib,
        32 * mib,
        64 * mib,
        128 * mib,
    )


def prewarm_pre_denoise_pools(device: torch.device) -> dict[str, int]:
    """Pre-warm GPU allocator segments, pinned CPU staging memory, and FlashInfer workspace."""
    stats = {"cuda_bytes": 0, "pinned_bytes": 0, "fi_workspace_warmed": 0}
    if not pre_denoise_opt_enabled() or device.type != "cuda" or not torch.cuda.is_available():
        return stats

    holders: list[torch.Tensor] = []
    try:
        with torch.cuda.device(device):
            for nbytes in pre_scratch_reserve_sizes():
                holders.append(torch.empty((nbytes,), dtype=torch.uint8, device=device))
                stats["cuda_bytes"] += nbytes
            del holders
            pin_bytes = 4 * 1024 * 1024
            pin_buf = torch.empty((pin_bytes,), dtype=torch.uint8, pin_memory=prefer_pinned())
            stats["pinned_bytes"] = pin_bytes
            del pin_buf
            try:
                from ...kernels.sdpa_flashinfer_cute import _get_or_alloc_workspace

                _get_or_alloc_workspace(device)
                stats["fi_workspace_warmed"] = 1
            except (ImportError, RuntimeError, OSError):
                stats["fi_workspace_warmed"] = 0
            torch.cuda.synchronize(device)
    except (RuntimeError, OSError) as exc:
        _TLLM_LOGGER.warning("Pre-denoise warmup pool pre-reservation skipped: %s", exc)
    return stats
