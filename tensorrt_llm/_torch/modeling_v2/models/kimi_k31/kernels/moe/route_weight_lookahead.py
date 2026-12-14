# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only cache hints for an eight-token projection followed by routed NVFP4 experts."""

from __future__ import annotations

from weakref import WeakValueDictionary

import torch

# A refit can replace either weight. Only a live layer keeps its corresponding registration alive.
_proj_histories: WeakValueDictionary[int, ExpertWeightHistory] = WeakValueDictionary()
_fc2_histories: WeakValueDictionary[int, ExpertWeightHistory] = WeakValueDictionary()


class ExpertWeightHistory:
    """The preceding route's frequency and local expert ID for each occupied eight-row tile."""

    def __init__(self, projection: torch.Tensor, up: torch.Tensor, down: torch.Tensor):
        self.projection = projection
        self.up = up
        self.down = down
        self.entries = torch.zeros(128, device=up.device, dtype=torch.int32)
        self.kv_lengths: torch.Tensor | None = None
        self.long_kda_capture = False


def prepare_history(
    experts, projection: torch.Tensor | None, previous: ExpertWeightHistory | None
) -> ExpertWeightHistory | None:
    if projection is None or projection.shape not in ((3072, 7168), (3040, 7168)):
        return None
    up, down = experts.fc1_weight, experts.fc2_weight
    if not (
        projection.is_cuda
        and projection.dtype == torch.bfloat16
        and projection.is_contiguous()
        and up.device == projection.device
        and down.device == projection.device
        and up.dtype == down.dtype == torch.uint8
        and up.is_contiguous()
        and down.is_contiguous()
        and up.data_ptr() % 16 == 0
        and up.shape == (448, 768, 1792)
        and down.shape == (448, 3584, 192)
        and torch.cuda.get_device_capability(up.device) == (10, 3)
    ):
        return None
    if (
        previous is not None
        and previous.projection is projection
        and previous.up is up
        and previous.down is down
    ):
        # Checkpoint reload can replace a parameter's storage while retaining its Python identity.
        result = previous
    else:
        result = ExpertWeightHistory(projection, up, down)
    _proj_histories[projection.data_ptr()] = result
    _fc2_histories[down.data_ptr()] = result
    return result


def projection_history(transposed_weight: torch.Tensor) -> ExpertWeightHistory | None:
    record = _proj_histories.get(transposed_weight.data_ptr())
    if (
        record is None
        or record.projection.data_ptr() != transposed_weight.data_ptr()
        or record.kv_lengths is None
    ):
        return None
    return record


def has_registered_fc2_history() -> bool:
    """Whether any live layer has registered an FC2 route-history buffer."""
    return bool(_fc2_histories)


def fc2_history(weight: torch.Tensor) -> ExpertWeightHistory | None:
    record = _fc2_histories.get(weight.data_ptr())
    return (
        record
        if record is not None
        and record.down.data_ptr() == weight.data_ptr()
        and record.kv_lengths is not None
        else None
    )
