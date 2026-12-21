# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent NVFP4 packing reference for TRTLLM-Gen host and device tests.

This module contains no tests. The ``test_`` prefix lets CBTS find direct importers.
"""

from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F

NVFP4_BLOCK_SIZE = 16
_INTERMEDIATE = 256
PACKING_LAYOUTS = [
    pytest.param(512, 512, True, id="swiglu-unpadded"),
    pytest.param(2880, 3072, True, id="swiglu-padded"),
    pytest.param(2880, 3072, False, id="ungated-padded"),
]


class ExpertOperands(NamedTuple):
    fc1_weight: torch.Tensor
    fc1_scale: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_scale: torch.Tensor


def raw_operands(
    hidden: int, padded_hidden: int, gated: bool, device: str = "cpu"
) -> ExpertOperands:
    generator = torch.Generator().manual_seed(18408)
    hidden_padding = padded_hidden - hidden
    fc1_rows = (2 if gated else 1) * _INTERMEDIATE
    return ExpertOperands(
        F.pad(
            torch.randint(256, (fc1_rows, hidden // 2), generator=generator, dtype=torch.uint8),
            (0, hidden_padding // 2),
        ).to(device),
        F.pad(
            torch.randint(
                127, (fc1_rows, hidden // NVFP4_BLOCK_SIZE), generator=generator, dtype=torch.uint8
            ),
            (0, hidden_padding // NVFP4_BLOCK_SIZE),
        ).to(device),
        F.pad(
            torch.randint(
                256, (hidden, _INTERMEDIATE // 2), generator=generator, dtype=torch.uint8
            ),
            (0, 0, 0, hidden_padding),
        ).to(device),
        F.pad(
            torch.randint(
                127,
                (hidden, _INTERMEDIATE // NVFP4_BLOCK_SIZE),
                generator=generator,
                dtype=torch.uint8,
            ),
            (0, 0, 0, hidden_padding),
        ).to(device),
    )


def reference_shuffle_rows(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.unflatten(0, (-1, 8, 4)).transpose(1, 2).flatten(0, 2)


def reference_fc1_rows(tensor: torch.Tensor, gated: bool) -> torch.Tensor:
    if gated:
        tensor = tensor.unflatten(0, (2, -1)).transpose(0, 1).flatten(0, 1)
    return reference_shuffle_rows(tensor)


def reference_scale_tiles(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = scales.shape
    tiles = scales.reshape(rows // 128, 4, 32, cols // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape_as(scales)


def reference_pack(raw: ExpertOperands, gated: bool) -> ExpertOperands:
    return ExpertOperands(
        reference_fc1_rows(raw.fc1_weight, gated),
        reference_scale_tiles(reference_fc1_rows(raw.fc1_scale, gated)),
        reference_shuffle_rows(raw.fc2_weight),
        reference_scale_tiles(reference_shuffle_rows(raw.fc2_scale)),
    )
