# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single helpers and constants the target imports that this tree does not define."""

from typing import Tuple

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.utils.fp8_utils import align, ceil_div, get_tma_aligned_size

#: Philox offsets between consecutive slots of a sampling offset window: the sampling ops read
#: one offset and draw several values per row from it, so each slot leaves them room before the
#: next one starts.
_RNG_SLOT_SPAN = 32


def is_sm_120f(sm_version=None) -> bool:
    """Whether the GPU (or ``sm_version``) is of the SM 12.x family."""
    if sm_version is None:
        sm_version = get_sm_version()
    return 120 <= sm_version < 130


def mapping_for_full_rows(mapping: Mapping) -> Mapping:
    """The mapping of a module that runs on every row of its rank's batch.

    That is ``mapping`` itself without attention DP. The target runs Helix context parallelism
    without attention DP, which its constructors check; attention DP is refused here as well.
    """
    if mapping.enable_attention_dp:
        raise ValueError(
            "The Kimi K3 Helix16 generation target runs without attention DP "
            "(enable_attention_dp must be False)."
        )
    return mapping


def slice_fp8_blockscale_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    start: int,
    end: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Select output rows ``[start, end)`` of an FP8 block-scaled weight, keeping its 128-row scale
    grid.

    Returns the weight slice, its scales and the leading output rows to crop. Supports raw FP32,
    DeepGEMM packed int32 and CuTe R128c4 uint8 scales.
    """
    if not 0 <= start < end <= weight.shape[0]:
        raise ValueError(f"Invalid output feature range [{start}, {end})")
    block_size = 128
    first = start // block_size * block_size
    last = min(ceil_div(end, block_size) * block_size, weight.shape[0])
    if weight_scale.dtype == torch.float32:
        scale = weight_scale[first // block_size : ceil_div(last, block_size)]
    elif weight_scale.dtype == torch.int32:
        # A row slice keeps the original leading dimension. Repack the small scale tensor to the
        # column-major TMA layout for this GEMM's N.
        rows = last - first
        aligned_rows = get_tma_aligned_size(rows, weight_scale.element_size())
        scale = weight_scale.new_empty((weight_scale.shape[1], aligned_rows)).t()[:rows]
        scale.copy_(weight_scale[first:last])
    elif weight_scale.dtype == torch.uint8:
        # R128c4 stores each 128-row tile contiguously across padded K32 columns. The rounded
        # weight slice selects whole scale tiles.
        if weight_scale.dim() != 1 or weight.shape[1] % 128:
            raise ValueError("R128c4 scales require a flat tensor and K divisible by 128")
        scale_cols = align(weight.shape[1] // 32, 4)
        expected_size = align(weight.shape[0], 128) * scale_cols
        if weight_scale.numel() != expected_size:
            raise ValueError(f"Expected {expected_size} R128c4 scale bytes")
        scale = weight_scale.narrow(0, first * scale_cols, align(last - first, 128) * scale_cols)
    else:
        raise NotImplementedError(
            "Sliced FP8 projections require FP32, packed int32 or R128c4 uint8 scales"
        )
    return weight[first:last], scale, start - first


class Fp8BlockScaleWeightSliceCache(torch.nn.Module):
    """Prepared output-slice scales of an FP8 block-scaled weight, kept as movable,
    non-persistent buffers."""

    def __init__(self) -> None:
        super().__init__()
        self._ranges: dict[tuple[int, int], tuple[int, int, int]] = {}

    def prepare(
        self, weight: torch.Tensor, weight_scale: torch.Tensor, start: int, end: int
    ) -> None:
        """Prepare the fixed slice ``[start, end)`` after the source weights are transformed."""
        if (start, end) in self._ranges:
            return
        sliced_weight, scale, crop = slice_fp8_blockscale_weight(weight, weight_scale, start, end)
        first = start - crop
        self.register_buffer(f"scale_{start}_{end}", scale, persistent=False)
        self._ranges[start, end] = (first, first + sliced_weight.shape[0], crop)

    def get(
        self, weight: torch.Tensor, start: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """A view of the live weight rows of ``[start, end)``, the prepared scale buffer and the
        leading rows to crop."""
        first, last, crop = self._ranges[start, end]
        return weight[first:last], self.get_buffer(f"scale_{start}_{end}"), crop


__all__ = [
    "Fp8BlockScaleWeightSliceCache",
    "_RNG_SLOT_SPAN",
    "is_sm_120f",
    "mapping_for_full_rows",
    "slice_fp8_blockscale_weight",
]
