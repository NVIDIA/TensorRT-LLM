# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step-input pack interface the target calls.

The target routes some host-to-device input copies through an engine-owned pack, which uploads a
step's inputs in one copy. This tree's engine has no pack, so no pack is ever active: every copy is
a plain non-blocking copy, issued in program order on the current stream, exactly as the pack
falls back to when it is not active.
"""

import torch


class StepInputPack:
    """Base class of a step-input pack (never instantiated by this tree's engine)."""

    issue_after_prepare = False

    def __init__(self, device: torch.device, *args, **kwargs) -> None:
        del device, args, kwargs
        self.open = False


def is_active(pack: StepInputPack) -> bool:
    """Whether ``pack`` is the active pack: never, here."""
    del pack
    return False


def copy_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """``dst.copy_(src, non_blocking=True)`` (no pack defers it here)."""
    return dst.copy_(src, non_blocking=True)


def copy_metadata_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """``dst.copy_(src, non_blocking=True)`` (no pack defers it here)."""
    return dst.copy_(src, non_blocking=True)


__all__ = ["StepInputPack", "copy_", "copy_metadata_", "is_active"]
