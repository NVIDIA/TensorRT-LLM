# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent NVFP4 packing reference for TRTLLM-Gen host and device tests."""

from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F

_BLOCK_SIZE = 16
_INTERMEDIATE = 256
_LAYOUTS = [
    pytest.param(512, 512, True, id="swiglu-unpadded"),
    pytest.param(2880, 3072, True, id="swiglu-padded"),
    pytest.param(2880, 3072, False, id="ungated-padded"),
]


class _ExpertOperands(NamedTuple):
    fc1_weight: torch.Tensor
    fc1_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_scale: torch.Tensor


def _raw_operands(
    hidden: int, padded_hidden: int, gated: bool, device: str = "cpu"
) -> _ExpertOperands:
    generator = torch.Generator().manual_seed(18408)
    hidden_padding = padded_hidden - hidden
    fc1_rows = (2 if gated else 1) * _INTERMEDIATE
    return _ExpertOperands(
        F.pad(
            torch.randint(256, (fc1_rows, hidden // 2), generator=generator, dtype=torch.uint8),
            (0, hidden_padding // 2),
        ).to(device),
        F.pad(
            torch.randint(
                127, (fc1_rows, hidden // _BLOCK_SIZE), generator=generator, dtype=torch.uint8
            ),
            (0, hidden_padding // _BLOCK_SIZE),
        ).to(device),
        F.pad(
            torch.randint(
                256, (hidden, _INTERMEDIATE // 2), generator=generator, dtype=torch.uint8
            ),
            (0, 0, 0, hidden_padding),
        ).to(device),
        F.pad(
            torch.randint(
                127, (hidden, _INTERMEDIATE // _BLOCK_SIZE), generator=generator, dtype=torch.uint8
            ),
            (0, 0, 0, hidden_padding),
        ).to(device),
    )


def _reference_shuffle_rows(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.unflatten(0, (-1, 8, 4)).transpose(1, 2).flatten(0, 2)


def _reference_fc1_rows(tensor: torch.Tensor, gated: bool) -> torch.Tensor:
    if gated:
        tensor = tensor.unflatten(0, (2, -1)).transpose(0, 1).flatten(0, 1)
    return _reference_shuffle_rows(tensor)


def _reference_scale_tiles(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = scales.shape
    tiles = scales.reshape(rows // 128, 4, 32, cols // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape_as(scales)


def _reference_pack(raw: _ExpertOperands, gated: bool) -> _ExpertOperands:
    return _ExpertOperands(
        _reference_fc1_rows(raw.fc1_weight, gated),
        _reference_scale_tiles(_reference_fc1_rows(raw.fc1_scale, gated)),
        _reference_shuffle_rows(raw.fc2_weight),
        _reference_scale_tiles(_reference_shuffle_rows(raw.fc2_scale)),
    )
