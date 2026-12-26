# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical comparisons for block-scaled activation outputs."""

import torch


def _assert_rows_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # A small rounding change can move a value across a quantization boundary.
    # Bound relative L2 error per token so a bad row cannot hide in a large batch.
    diff = actual - expected
    diff.masked_fill_(actual.isnan() & expected.isnan(), 0.0)
    error = diff.norm(dim=1)
    limit = 0.01 * expected.nan_to_num().norm(dim=1) + 1e-5
    assert (error <= limit).all(), f"Max error relative to tolerance: {(error / limit).max()}"


def assert_nvfp4_close(
    actual: torch.Tensor,
    scales: torch.Tensor,
    expected: torch.Tensor,
    ref_scales: torch.Tensor,
    global_scale: torch.Tensor,
) -> None:
    """Compare E2M1 pairs decoded with linear E4M3 scales, one per 16 elements."""
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=actual.device)
    table = torch.cat((values, -values))

    def decode(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
        codes = torch.stack((q & 15, q >> 4), dim=-1)
        blocks = table[codes.int()].reshape(q.shape[0], -1, 16)
        scale = sf.view(torch.float8_e4m3fn).float() / global_scale
        return (blocks * scale.unsqueeze(-1)).flatten(1)

    # Limit temporary storage for the multi-wave replay test.
    for start in range(0, actual.shape[0], 2048):
        rows = slice(start, start + 2048)
        _assert_rows_close(
            decode(actual[rows], scales[rows]), decode(expected[rows], ref_scales[rows])
        )


def assert_mxfp8_close(
    actual: torch.Tensor, scales: torch.Tensor, expected: torch.Tensor, ref_scales: torch.Tensor
) -> None:
    """Compare decoded E4M3 activations using only live rows of 128x4 swizzled scales."""

    def decode(q: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
        rows, hidden = q.shape
        tiles = sf.view(torch.float8_e8m0fnu).float().reshape(-1, hidden // 128, 32, 4, 4)
        scale = tiles.permute(0, 3, 2, 1, 4).reshape(-1, hidden // 32, 1)[:rows]
        blocks = q.view(torch.float8_e4m3fn).float().reshape(rows, -1, 32)
        return (blocks * scale).flatten(1)

    _assert_rows_close(decode(actual, scales), decode(expected, ref_scales))
