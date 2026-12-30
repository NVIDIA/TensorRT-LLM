# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host metadata for global attention, uploaded once for all layers of a context-carrying step."""

import torch

from tensorrt_llm._torch.pyexecutor import device_copy


class _CopySite(device_copy.CopySiteEnum):
    SCRATCH_DESCRIPTORS = ("ergo.context_scratch_descriptors", device_copy.Direction.H2D)
    CONTEXT_DESCRIPTORS = ("ergo.context_append_descriptors", device_copy.Direction.H2D)


def copy_context_descriptors(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    dest = torch.empty_like(source, device=device)
    device_copy.copy(_CopySite.CONTEXT_DESCRIPTORS, dest, source)
    return dest


def copy_scratch_descriptors(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    dest = torch.empty_like(source, device=device)
    device_copy.copy(_CopySite.SCRATCH_DESCRIPTORS, dest, source)
    return dest
